#!/usr/bin/env python3
"""Real-time vehicle detection / classification pipeline built on NVIDIA DeepStream.

    source -> nvstreammux -> PGIE (detector) -> nvtracker -> SGIE (vehicle type)
           -> nvvideoconvert -> nvdsosd -> [ dashboard | display | file | fake ]

Run from the repository root:

    python3 -m pipeline.main --config configs/app_config.yml
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
import signal
import sys
from pathlib import Path
from typing import Optional

import yaml
import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

from .analytics import TrafficAnalytics  # noqa: E402
from .probes import MetadataProbe  # noqa: E402
from .publisher import DashboardPublisher  # noqa: E402

log = logging.getLogger("pipeline")


# --------------------------------------------------------------------------- helpers
def make_element(factory: str, name: str) -> Gst.Element:
    el = Gst.ElementFactory.make(factory, name)
    if el is None:
        raise RuntimeError(
            f"Could not create GStreamer element '{factory}' ({name}). "
            "Is DeepStream installed and are you inside the DeepStream container?")
    return el


def caps_filter(name: str, caps: str) -> Gst.Element:
    f = make_element("capsfilter", name)
    f.set_property("caps", Gst.Caps.from_string(caps))
    return f


def to_uri(source: str) -> str:
    """Accept rtsp://, file:// or a plain filesystem path."""
    return source if "://" in source else Path(source).expanduser().resolve().as_uri()


def abspath(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def load_config(path: str, args: argparse.Namespace) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # Precedence: CLI flag > environment variable > YAML file
    cfg["source"]["uri"] = args.source or os.getenv("SOURCE_URI") or cfg["source"]["uri"]
    cfg["output"]["mode"] = args.output or cfg["output"]["mode"]
    cfg["dashboard"]["url"] = args.dashboard_url or os.getenv("DASHBOARD_URL") or cfg["dashboard"]["url"]
    return cfg


# --------------------------------------------------------------------------- pipeline
class VehiclePipeline:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.uri = to_uri(cfg["source"]["uri"])
        self.is_live = self.uri.startswith(("rtsp://", "rtsps://", "http://", "https://"))
        mux = cfg["streammux"]
        self.width, self.height = mux["width"], mux["height"]

        a = cfg["analytics"]
        line = a["counting_line"]
        self.analytics = TrafficAnalytics(
            a["count_labels"], line["start"], line["end"],
            self.width, self.height, a.get("history_seconds", 120))
        self.probe = MetadataProbe(self.analytics, line["start"], line["end"], self.width, self.height)

        self.publisher: Optional[DashboardPublisher] = None
        self.loop = GLib.MainLoop()
        self.pipeline = Gst.Pipeline.new("vehicle-analytics")
        self._stopping = False
        self._retries = 0
        self._frames_at_restart = 0
        self._build()

    # ----------------------------------------------------------------- construction
    def _build(self) -> None:
        cfg, p = self.cfg, self.pipeline
        mux_cfg = cfg["streammux"]

        # 1. Source: uridecodebin picks the right (NVIDIA hardware) decoder automatically.
        self.source = make_element("uridecodebin", "source")
        self.source.set_property("uri", self.uri)
        self.source.connect("pad-added", self._on_pad_added)
        self.source.connect("source-setup", self._on_source_setup)

        # 2. Batch frames from all sources into one buffer for inference.
        self.mux = make_element("nvstreammux", "mux")
        self.mux.set_property("width", mux_cfg["width"])
        self.mux.set_property("height", mux_cfg["height"])
        self.mux.set_property("batch-size", mux_cfg["batch_size"])
        self.mux.set_property("batched-push-timeout", mux_cfg["batched_push_timeout"])
        self.mux.set_property("live-source", self.is_live)
        self.mux_sinkpad = getattr(self.mux, "request_pad_simple", self.mux.get_request_pad)("sink_0")

        # 3. Primary detector (PGIE): vehicles, persons, bicycles, road signs.
        pgie = make_element("nvinfer", "pgie")
        pgie.set_property("config-file-path", abspath(cfg["pgie"]["config"]))

        # 4. Tracker: assigns a persistent ID to each detected object.
        t = cfg["tracker"]
        tracker = make_element("nvtracker", "tracker")
        tracker.set_property("tracker-width", t["width"])
        tracker.set_property("tracker-height", t["height"])
        tracker.set_property("ll-lib-file", t["lib"])
        tracker.set_property("ll-config-file", t["config"])
        tracker.set_property("gpu-id", 0)

        chain = [self.mux, pgie, tracker]

        # 5. Secondary classifier (SGIE): vehicle type of each tracked car.
        if cfg["sgie"]["enabled"]:
            sgie = make_element("nvinfer", "sgie")
            sgie.set_property("config-file-path", abspath(cfg["sgie"]["config"]))
            chain.append(sgie)

        # 6. Convert to RGBA so nvdsosd can draw boxes/text/lines.
        conv = make_element("nvvideoconvert", "conv")
        rgba = caps_filter("rgba", "video/x-raw(memory:NVMM), format=RGBA")
        osd = make_element("nvdsosd", "osd")
        chain += [conv, rgba, osd]

        for el in [self.source] + chain:
            p.add(el)
        self._link(*chain)

        # Metadata probe on the OSD sink pad: all inference results are available here.
        osd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, self.probe.on_buffer, 0)

        self._build_output(osd)

    def _build_output(self, last: Gst.Element) -> None:
        out, p = self.cfg["output"], self.pipeline
        mode = out["mode"]
        els = []

        if mode == "dashboard":
            # Annotated frames -> JPEG -> HTTP -> MJPEG stream in the browser.
            fps = out.get("jpeg_fps", 10)
            conv = make_element("nvvideoconvert", "out_conv")
            i420 = caps_filter("i420", "video/x-raw, format=I420")
            rate = make_element("videorate", "rate")
            rate_caps = caps_filter("rate_caps", f"video/x-raw, framerate={fps}/1")
            enc = make_element("jpegenc", "jpeg")
            enc.set_property("quality", out.get("jpeg_quality", 80))
            sink = make_element("appsink", "sink")
            sink.set_property("emit-signals", True)
            sink.set_property("max-buffers", 1)
            sink.set_property("drop", True)
            sink.set_property("sync", True)           # pace file playback at real-time speed
            sink.connect("new-sample", self._on_new_sample)
            els = [conv, i420, rate, rate_caps, enc, sink]
        elif mode == "display":
            if platform.machine() == "aarch64":      # Jetson needs an EGL transform
                els.append(make_element("nvegltransform", "egl"))
            sink = make_element("nveglglessink", "sink")
            sink.set_property("sync", True)
            els.append(sink)
        elif mode == "file":
            conv = make_element("nvvideoconvert", "out_conv")
            i420 = caps_filter("i420", "video/x-raw(memory:NVMM), format=I420")
            enc = make_element("nvv4l2h264enc", "enc")
            parse = make_element("h264parse", "parse")
            mux = make_element("qtmux", "qtmux")
            sink = make_element("filesink", "sink")
            sink.set_property("location", abspath(out["file_path"]))
            sink.set_property("sync", False)
            els = [conv, i420, enc, parse, mux, sink]
        elif mode == "fake":
            sink = make_element("fakesink", "sink")
            sink.set_property("sync", False)         # run as fast as possible (benchmarking)
            els = [sink]
        else:
            raise ValueError(f"Unknown output.mode '{mode}' (dashboard | display | file | fake)")

        for el in els:
            p.add(el)
        self._link(last, *els)

    @staticmethod
    def _link(*elements: Gst.Element) -> None:
        for a, b in zip(elements, elements[1:]):
            if not a.link(b):
                raise RuntimeError(f"Failed to link {a.get_name()} -> {b.get_name()}")

    # ----------------------------------------------------------------- callbacks
    def _on_source_setup(self, _bin, source) -> None:
        # Only RTSP sources expose these properties.
        latency = self.cfg["source"].get("rtsp_latency_ms", 200)
        if source.find_property("latency") is not None:
            source.set_property("latency", latency)

    def _on_pad_added(self, _src, pad) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        structure = caps.get_structure(0)
        if not structure.get_name().startswith("video"):
            return                                   # ignore audio pads
        if not caps.get_features(0).contains("memory:NVMM"):
            log.error("Decoder output is not in NVMM memory: the NVIDIA hardware decoder was "
                      "not selected. Run /opt/nvidia/deepstream/deepstream/user_additional_install.sh")
            self.loop.quit()
            return
        if self.mux_sinkpad.is_linked():
            return
        if pad.link(self.mux_sinkpad) != Gst.PadLinkReturn.OK:
            log.error("Failed to link decoder to nvstreammux")
            self.loop.quit()

    def _on_new_sample(self, sink) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        if sample is None or self.publisher is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if ok:
            try:
                data = bytes(mapinfo.data)
            finally:
                buf.unmap(mapinfo)
            self.publisher.push_frame(data)
        return Gst.FlowReturn.OK

    # ----------------------------------------------------------------- bus / lifecycle
    def _on_bus(self, _bus, msg) -> bool:
        t = msg.type
        if t == Gst.MessageType.EOS:
            if self._stopping:
                self.loop.quit()
            elif self.is_live:
                log.warning("Stream ended (EOS).")
                self._handle_failure()
            elif self.cfg["source"].get("loop", False):
                log.info("End of file reached, looping.")
                self.pipeline.seek_simple(
                    Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)
            else:
                log.info("End of stream.")
                self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            log.error("%s: %s (%s)", msg.src.get_name(), err.message, dbg)
            self._handle_failure()
        elif t == Gst.MessageType.WARNING:
            warn, _ = msg.parse_warning()
            log.warning("%s: %s", msg.src.get_name(), warn.message)
        return True

    def _handle_failure(self) -> None:
        """RTSP: retry with a delay. Anything else: shut down cleanly."""
        rc = self.cfg["source"].get("reconnect", {})
        if not (self.is_live and rc.get("enabled", True)) or self._stopping:
            self.exit_code = 1
            self.loop.quit()
            return
        if self.analytics.frame_count > self._frames_at_restart:
            self._retries = 0                        # we made progress since last restart
        self._retries += 1
        if self._retries > rc.get("max_retries", 10):
            log.error("Giving up after %d reconnect attempts.", self._retries - 1)
            self.exit_code = 1
            self.loop.quit()
            return
        delay = rc.get("delay_sec", 3)
        log.info("Reconnecting in %ss (attempt %d)...", delay, self._retries)
        self.pipeline.set_state(Gst.State.NULL)
        GLib.timeout_add_seconds(delay, self._restart)

    def _restart(self) -> bool:
        self._frames_at_restart = self.analytics.frame_count
        self.pipeline.set_state(Gst.State.PLAYING)
        return False                                 # run once

    def _on_signal(self) -> bool:
        """SIGINT/SIGTERM: send EOS so files are finalised, force quit after 5 s."""
        if self._stopping:
            self.loop.quit()
            return True
        log.info("Shutting down...")
        self._stopping = True
        self.pipeline.send_event(Gst.Event.new_eos())
        GLib.timeout_add_seconds(5, lambda: self.loop.quit() or False)
        return True

    exit_code = 0

    def run(self) -> int:
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self._on_signal)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self._on_signal)

        if self.cfg["output"]["mode"] == "dashboard":
            d = self.cfg["dashboard"]
            self.publisher = DashboardPublisher(d["url"], self.analytics, d.get("publish_interval_sec", 0.5))
            self.publisher.start()

        log.info("Starting pipeline: %s", self.uri)
        self.pipeline.set_state(Gst.State.PLAYING)
        try:
            self.loop.run()
        finally:
            self.pipeline.set_state(Gst.State.NULL)
            if self.publisher:
                self.publisher.stop()
            snap = self.analytics.snapshot()
            log.info("Done. frames=%d unique_vehicles=%d line_in=%d line_out=%d",
                     snap["frame_count"], snap["unique"]["total"],
                     snap["line"]["in"]["total"], snap["line"]["out"]["total"])
        return self.exit_code


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepStream vehicle analytics pipeline")
    ap.add_argument("--config", default="configs/app_config.yml")
    ap.add_argument("--source", help="Override source.uri (rtsp://, file:// or path)")
    ap.add_argument("--output", choices=["dashboard", "display", "file", "fake"],
                    help="Override output.mode")
    ap.add_argument("--dashboard-url", help="Override dashboard.url")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    Gst.init(None)
    cfg = load_config(args.config, args)
    return VehiclePipeline(cfg).run()


if __name__ == "__main__":
    sys.exit(main())

"""DeepStream metadata probe.

A GStreamer *pad probe* is a callback that runs on every buffer passing through a
pad. We attach one to the sink pad of `nvdsosd`, i.e. after inference + tracking +
classification are finished but before boxes are drawn. For each frame it:

  1. walks   batch_meta -> frame_meta -> obj_meta (-> classifier_meta -> label_info)
  2. converts the metadata into plain Python objects (DetectedObject)
  3. feeds them to TrafficAnalytics
  4. attaches an on-screen overlay (counts + counting line) as display metadata
"""
from __future__ import annotations

import logging
from typing import Callable, Iterator, List, Optional

import pyds
from gi.repository import Gst

from .analytics import DetectedObject, TrafficAnalytics

log = logging.getLogger(__name__)

# nvtracker writes this value into object_id when an object has no track yet.
UNTRACKED_ID = 0xFFFFFFFFFFFFFFFF


def iter_glist(head, cast: Callable) -> Iterator:
    """Iterate a pyds GList, casting each node. Handles pyds' StopIteration quirk."""
    node = head
    while node is not None:
        try:
            item = cast(node.data)
        except StopIteration:
            return
        yield item
        try:
            node = node.next
        except StopIteration:
            return


def vehicle_type_of(obj_meta) -> Optional[str]:
    """Return the label produced by the secondary classifier (SGIE), if any."""
    for cls_meta in iter_glist(obj_meta.classifier_meta_list, pyds.NvDsClassifierMeta.cast):
        for info in iter_glist(cls_meta.label_info_list, pyds.NvDsLabelInfo.cast):
            if info.result_label:
                return info.result_label
    return None


class MetadataProbe:
    def __init__(self, analytics: TrafficAnalytics, line_start, line_end,
                 frame_w: int, frame_h: int) -> None:
        self.analytics = analytics
        self.frame_w, self.frame_h = frame_w, frame_h
        self.line_px = (
            int(line_start[0] * frame_w), int(line_start[1] * frame_h),
            int(line_end[0] * frame_w), int(line_end[1] * frame_h),
        )

    # Signature required by Gst: (pad, info, user_data) -> Gst.PadProbeReturn
    def on_buffer(self, pad, info, _user_data) -> Gst.PadProbeReturn:
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        for frame_meta in iter_glist(batch_meta.frame_meta_list, pyds.NvDsFrameMeta.cast):
            objects: List[DetectedObject] = []
            for obj in iter_glist(frame_meta.obj_meta_list, pyds.NvDsObjectMeta.cast):
                if obj.object_id == UNTRACKED_ID:
                    continue                          # no tracker ID yet -> cannot count reliably
                r = obj.rect_params
                objects.append(DetectedObject(
                    track_id=int(obj.object_id),
                    label=obj.obj_label,
                    bbox=(r.left, r.top, r.width, r.height),
                    vehicle_type=vehicle_type_of(obj),
                ))
            stats = self.analytics.process_frame(objects)
            self._add_overlay(batch_meta, frame_meta, stats)
        return Gst.PadProbeReturn.OK

    def _add_overlay(self, batch_meta, frame_meta, stats) -> None:
        in_view, n_in, n_out, unique = stats
        display = pyds.nvds_acquire_display_meta_from_pool(batch_meta)

        display.num_labels = 1
        txt = display.text_params[0]
        txt.display_text = f"In view: {in_view}   Total: {unique}   Crossed in: {n_in}   out: {n_out}"
        txt.x_offset, txt.y_offset = 12, 12
        txt.font_params.font_name = "Serif"
        txt.font_params.font_size = 14
        txt.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
        txt.set_bg_clr = 1
        txt.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)

        display.num_lines = 1
        line = display.line_params[0]
        line.x1, line.y1, line.x2, line.y2 = self.line_px
        line.line_width = 3
        line.line_color.set(0.95, 0.69, 0.2, 1.0)     # amber, like a lane marking

        pyds.nvds_add_display_meta_to_frame(frame_meta, display)

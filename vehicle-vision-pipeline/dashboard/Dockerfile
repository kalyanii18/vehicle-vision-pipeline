FROM python:3.11-slim
WORKDIR /app
COPY requirements/dashboard.txt requirements/dashboard.txt
RUN pip install --no-cache-dir -r requirements/dashboard.txt
COPY dashboard dashboard
EXPOSE 8000
CMD ["uvicorn", "dashboard.server:app", "--host", "0.0.0.0", "--port", "8000"]

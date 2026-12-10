FROM python:3.11-slim
WORKDIR /app
COPY . /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
EXPOSE 20550
CMD ["python3", "-m", "quarrybench", "--root", "/data", "serve", "--host", "0.0.0.0", "--port", "20550"]

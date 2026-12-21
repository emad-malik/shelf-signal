FROM python:3.12-slim
WORKDIR /app
COPY demo/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY demo/ demo/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "demo.app:app", "--host", "0.0.0.0", "--port", "8000"]

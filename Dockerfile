FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy files relative to the build context (backend/)
COPY requirements.txt /app/requirements.txt
COPY app /app/app

# Install dependencies
RUN pip install --no-cache-dir -r /app/requirements.txt

EXPOSE 8000

# Start the backend app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Flask hand-sign digit recognizer
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Do not run the web server as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 9000
CMD ["flask", "--app", "app", "run", "--host", "0.0.0.0", "--port", "9000"]

# Container image for the MemeGenerator API (meme_api.py)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ffmpeg renders clips; fonts-dejavu-core gives the default caption font
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY meme_api.py auth.py db.py meme_generator-1.0.py ./

# Asset catalog: lists the S3 images and clips the API serves
COPY data/media_catalog.json /app/data/media_catalog.json

EXPOSE 8000
CMD ["uvicorn", "meme_api:app", "--host", "0.0.0.0", "--port", "8000"]

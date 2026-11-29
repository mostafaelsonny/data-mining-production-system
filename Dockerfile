FROM python:3.12-slim

# install build tools needed for numpy, xgboost, etc.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# copy the whole project into the image
COPY . /app

# Install the same pinned-by-range dependencies used by the project.
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Default: train all three models. Override this command to evaluate or predict.
CMD ["python", "-m", "src.regression.model"]

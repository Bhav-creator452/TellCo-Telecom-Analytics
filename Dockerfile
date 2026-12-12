
FROM python:3.13-slim

WORKDIR /app

# Install the project dependencies
COPY pyproject.toml .

# Copy application source code
COPY src/ ./src/

# Install the TellCo package and runtime dependencies
RUN pip install --no-cache-dir .

# Copy the trained model
COPY models/random_forest_satisfaction_proxy.pkl ./models/random_forest_satisfaction_proxy.pkl

# Make the model available at the expected project path
ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "tellco_analytics.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

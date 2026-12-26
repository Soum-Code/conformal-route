# CPU image for the routing API. The small model (about 3 GB) is downloaded on first start into /models.
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY conformal_route conformal_route
RUN pip install --no-cache-dir .
COPY router_config.json ./
RUN useradd --create-home app && mkdir /models logs && chown app /models logs
USER app
ENV HF_HOME=/models
EXPOSE 8000
CMD ["uvicorn", "--factory", "conformal_route.api:app_from_env", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12.10-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3

WORKDIR /life_expectancy

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev

COPY ["life_expectancy_predict.py","life-expectancy-model.bin","./"]

EXPOSE 9696
ENTRYPOINT ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]

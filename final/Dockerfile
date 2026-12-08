FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml run.py ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps .
ENTRYPOINT ["avito-ctr"]

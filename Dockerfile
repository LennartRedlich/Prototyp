FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY prototype/ prototype/
COPY config/ config/
COPY data/ data/
COPY tests/ tests/
COPY run.py evaluate.py ./

# Usage: docker compose run --rm app run.py --set dev --modes A B C
#        docker compose run --rm app -m pytest -q
ENTRYPOINT ["python"]
CMD ["run.py", "--set", "dev", "--modes", "A", "B", "C"]

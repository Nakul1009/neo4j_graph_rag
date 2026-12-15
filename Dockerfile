FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py loop_faqs.py dpdp_questions.txt ./
COPY core/ ./core/
COPY data/ ./data/
COPY tests/ ./tests/

RUN useradd -m raguser && chown -R raguser:raguser /app
USER raguser

CMD ["tail", "-f", "/dev/null"]

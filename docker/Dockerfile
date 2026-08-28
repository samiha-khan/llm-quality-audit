FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY rubrics ./rubrics
COPY data ./data
RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["uvicorn", "llm_audit.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

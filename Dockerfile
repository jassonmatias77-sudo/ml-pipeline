FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt

COPY mlpipeline/ mlpipeline/
COPY serve.py main.py conftest.py ./

RUN useradd --create-home appuser
USER appuser

EXPOSE 8001
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8001"]
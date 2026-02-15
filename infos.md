# Generate a sample PDF for demo
python scripts/bootstrap_sample_docs.py

# Run the backend (FastAPI)
uvicorn backend.app.main:app --reload --port 8000
# Health check
curl http://localhost:8000/health

# Run the forntend
streamlit run ui/streamlit_app.py
python -m streamlit run ui/streamlit_app.py



# Ingest via API

* Upload endpoint:
POST /ingest/upload (multipart)
- Folder ingestion endpoint (backend machine path):
POST /ingest/folder
python scripts/ingest_folder.py --backend http://localhost:8000 --path sample_docs


# Evaluation (precision@k + citation coverage)
python scripts/evaluate.py --backend http://localhost:8000 --eval-file eval/eval_questions.jsonl --k 5

# Run test
pytest -q


docker run -d --name rag-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_USER=postgres -e POSTGRES_DB=ragdb -p 5432:5432 pgvector/pgvector:pg16

docker stop rag-postgres
docker rm rag-postgres

docker volume create rag_postgres_data

docker run -d --name rag-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_USER=postgres -e POSTGRES_DB=ragdb -p 5432:5432 -v rag_postgres_data:/var/lib/postgresql/data pgvector/pgvector:pg16


docker exec -it rag-postgres psql -U postgres -d ragdb -c "\dx"


# Run Bacend
#!/bin/bash


# cd ~/PythonProjects
# source myenv/bin/activate

set -e

echo "==================================" echo " RAG PROJECT SETUP FOR MAC" echo "=================================="

# 1. Install Homebrew if missing

if ! command -v brew >/dev/null 2>&1; then echo "Installing Homebrew..." /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" fi

# 2. Install uv

if ! command -v uv >/dev/null 2>&1; then echo "Installing uv..." brew install uv fi

# 3. Create project directory

PROJECT_DIR="$HOME/RAG-Project" mkdir -p "$PROJECT_DIR" cd "$PROJECT_DIR"

# 4. Install Python 3.12

echo "Installing Python 3.12..." uv python install 3.12

#   5. Create virtual environment

echo "Creating virtual environment..." uv venv --python 3.12 .venv

# 6. Activate environment

source .venv/bin/activate

# 7. Upgrade pip

python -m pip install --upgrade pip

# 8. Install required packages

echo "Installing Python packages..."

uv pip install
streamlit
chromadb
ollama
pypdf
rank_bm25
sentence-transformers
numpy
pandas
fastapi
"uvicorn[standard]"
python-multipart
httpx
python-dotenv

#9. Save requirements

python -m pip freeze > requirements.txt

echo "==================================" echo " INSTALLATION COMPLETED!" echo "=================================="

echo "Project directory: $PROJECT_DIR" echo "Python version:" python --version

echo "" echo "To activate your environment later:" echo "cd ~/RAG-Project" echo "source .venv/bin/activate"
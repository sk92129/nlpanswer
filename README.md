


powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"


uv sync

uv run main.py
or:

uv run python main.py

for the server:

uv run python server.py



<img width="596" height="373" alt="image" src="https://github.com/user-attachments/assets/650d963f-d981-4e8e-bd67-f1ae03004c89" />

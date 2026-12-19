# Docker Desktop (Windows) — install and test

This document shows step-by-step commands to install Docker Desktop on Windows and run the project's docker-compose setup locally.

1. Install Docker Desktop

- Download Docker Desktop for Windows: https://www.docker.com/get-started
- During install you may be prompted to enable WSL 2. Follow the installer prompts. If you need manual WSL2 install guidance see Microsoft docs: https://docs.microsoft.com/windows/wsl/install
- After installation, start Docker Desktop and sign in if requested.

2. Verify Docker CLI is available

Open PowerShell and run:

```powershell
docker --version
docker compose version
```

If these commands print versions, Docker is available.

3. Dependency definitions

Dependency groups and pins live in `pyproject.toml`. `requirements.txt` is only
a compatibility entry point for installing the complete development stack.
Do not replace it with `pip freeze`; Docker installs the scoped `api` and
`frontend` groups directly.

4. Run the project's compose setup

From the project root run the included helper script (recommended):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_docker_compose.ps1
```

Or run the docker compose commands manually:

```powershell
# build and start (detached)
docker compose up --build -d
# or legacy binary if above fails
# docker-compose up --build -d

# check containers
docker compose ps

# tail logs
docker compose logs --tail 200 backend
docker compose logs --tail 200 frontend

# stop & remove
docker compose down
```

5. Verify services

- Backend root: http://localhost:8000/ returns a JSON status.
- Streamlit frontend: http://localhost:8501

6. If you see errors

- "docker: command not found" — install Docker Desktop / ensure `docker` on PATH.
- Shadow models: the pinned JSON tree artifacts under `final/shadow_artifacts/` are copied into the backend image. No pickled model files are used at runtime.
- The `/bb` terminal and the pre-v1 routes are off by default. Set `BB_TERMINAL_ENABLED=true` or `LEGACY_ROUTES_ENABLED=true` before `docker compose up` to use them locally.
- Port conflicts: change mappings in `docker-compose.yml`.

If the containers fail to start, paste the logs from `docker compose logs backend` and `docker compose logs frontend` here and I'll help debug.

# Deploy ModelForge on EC2

GitHub Actions builds and smoke-tests the stack, then pushes the verified
backend and frontend images to Docker Hub. The Actions repository variable
`DOCKERHUB_USERNAME` selects the Docker Hub namespace. The Actions secret
`DOCKERHUB_TOKEN` holds a Docker Hub access token with write permission.

Run the stack on one x86-64 Linux EC2 instance with Docker Compose and
persistent EBS storage. Start with 4 GiB of RAM for the API and CPU worker.
Check out the commit you want to deploy, copy `.env.example` to `.env`, and
set the DagsHub token and username. Add the Docker Hub namespace and full
commit SHA of the successful CI run:

```dotenv
DOCKERHUB_USERNAME=<docker-hub-namespace>
MODELFORGE_IMAGE_REVISION=<full-git-commit-sha>
```

For a private Docker Hub repository, authenticate the EC2 Docker client with
a Docker Hub token that has read access. From the repository root, run:

```bash
docker compose -f docker-compose.yml -f infra/aws/compose.images.yml pull
docker compose -f docker-compose.yml -f infra/aws/compose.images.yml up -d --no-build
```

Keep Docker's data directory on persistent EBS storage for the SQLite state,
model cache, and Prometheus data. Use an SSH tunnel to local port 3000 for
the first private demo. For public access, put a reverse proxy with HTTPS
and sign-in in front of Next.js. The backend and Prometheus ports are bound
to loopback. Check the backend at `http://127.0.0.1:8000/health` after the
worker restores the benchmark model.

Provision EC2 only after an authenticated AWS CLI profile passes
`aws sts get-caller-identity`. For AWS Academy, use the temporary credentials
from the active Learner Lab session.

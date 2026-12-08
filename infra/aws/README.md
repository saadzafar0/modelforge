# Deploy ModelForge on EC2

The Platform CI workflow checks Python and Next.js, then builds and smoke-tests
the Compose stack. On a push to `main` or a manual run on `main`, it publishes
the two verified images to Docker Hub with the full commit SHA and deploys them
over SSH. The API and worker use the same backend image and share the state
volume. The frontend and Prometheus run on the same EC2 host.

## GitHub Actions settings

In the GitHub repository, open **Settings → Secrets and variables → Actions**.

| Actions variable | Value |
| --- | --- |
| `DOCKERHUB_USERNAME` | Docker Hub namespace containing the `modelforge` repository. |
| `EC2_HOST` | Stable EC2 public IP or DNS name, for example `3.26.156.110` if still assigned to this instance. |
| `EC2_SSH_USER` | Optional. Defaults to `ubuntu`. Set it if your AMI uses a different user. |
| `EC2_SSH_KNOWN_HOSTS` | Verified OpenSSH known_hosts line for the exact host in `EC2_HOST`, e.g. `3.26.156.110 ssh-ed25519 AAAA…`. Use the full public key line, not the SHA256 fingerprint. Verify the key via a trusted EC2 session before saving it. |
| `MLFLOW_TRACKING_USERNAME` | DagsHub username for the account that owns the token below. |

| Actions secret | Value |
| --- | --- |
| `DOCKERHUB_TOKEN` | Docker Hub access token with write access to the `modelforge` repository. |
| `EC2_SSH_PRIVATE_KEY` | Full multiline private key for the deployment user, including its header and footer. Use a dedicated deployment key whose public key is authorized on the EC2 host. The unattended workflow needs a key without a passphrase. |
| `MODELFORGE_DAGSHUB_TOKEN` | DagsHub token for the configured account, with access to the project's DVC and MLflow resources. Training and dataset versioning require write access. |

The workflow writes a private `.env` on EC2. It sets
`MODELFORGE_IMAGE_REVISION` from the CI run and enables benchmark bootstrap.
The existing Compose configuration supplies the API URL and port defaults.

## Prepare EC2

Use one x86-64 Linux EC2 instance with Docker Engine, Docker Compose v2
supporting `!reset` and `up --wait`, and curl. Start with 4 GiB of RAM for
the API and CPU worker. Make Docker available to the deployment user and keep
Docker's data directory on persistent EBS storage. The EC2 SSH port must be
reachable from the GitHub Actions runner. If the Docker Hub repository is
private, run `docker login` on EC2 as the deployment user with a read-only
token before the first deployment.

The workflow creates `~/modelforge` and checks the frontend proxy, Prometheus,
and the API's model readiness. EC2 publishes the frontend on TCP port 80.
Allow inbound TCP 80 in the EC2 security group to open the dashboard at
`http://<EC2_HOST>`. Anyone who can reach this port can use the dashboard and
its proxied API over plain HTTP. The backend and Prometheus host ports bind
to loopback. For a
private demo, open an SSH tunnel from your computer and visit
`http://localhost:3000`:

```bash
ssh -N -L 3000:127.0.0.1:3000 ubuntu@<EC2_HOST>
```

## Check the FastAPI scrape from EC2

SSH into the EC2 instance and query the loopback-bound Prometheus API:

```bash
curl -fsS --get --data-urlencode 'query=up{job="modelforge"}' \
  http://127.0.0.1:9090/api/v1/query
```

Look for a result with `metric.instance` set to `api:8000` and
`value` containing the sample timestamp followed by `"1"`. A value of
`"0"` means the last scrape failed. If the result is empty just after
startup, wait for the first scrape (the interval is 10 seconds) and
run the query again.

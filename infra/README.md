# infra

Dockerfile, Docker Compose stack (api, worker, Postgres, Valkey) with health and readiness checks.
Lands in R1 (issue #45). Everything runs locally at zero cost.

## Serving the console (decided with the 2026-12-23 review)

Caddy serves the static build and proxies the API. No nginx container. Use `handle`, not
`handle_path`, so the `/api` prefix reaches Flask. Add this site block to the existing Caddyfile
(never overwrite the shared file); `/api/v1/system` stays behind Caddy basic auth until app auth (R2).

```
payments.example.com {
	handle /api/* {
		basic_auth /api/v1/system {
			admin <bcrypt hash>
		}
		reverse_proxy api:8000
	}
	handle /health {
		reverse_proxy api:8000
	}
	handle {
		root * /srv/console/dist
		try_files {path} /index.html
		file_server
	}
}
```

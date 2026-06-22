//! HTTP control-plane API for fission (axum).
//!
//! Endpoints: `GET /health`, `GET /metrics` (Prometheus text), `POST /v1/schedule`
//! (least-loaded placement over a runner pool), `GET /v1/bench` (ESS / GRPO-degeneracy sweep).

use axum::{
    extract::Query,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};

/// Build the control-plane router (no shared state).
pub fn app() -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/schedule", post(schedule))
        .route("/v1/bench", get(bench))
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics() -> String {
    "# HELP fission_up 1 if the API is serving\n\
     # TYPE fission_up gauge\n\
     fission_up 1\n"
        .to_string()
}

#[derive(Deserialize)]
struct ScheduleReq {
    capacities: Vec<usize>,
    count: usize,
}

#[derive(Serialize)]
struct ScheduleResp {
    placed: usize,
    total_capacity: usize,
    assignments: Vec<Option<usize>>,
}

async fn schedule(Json(req): Json<ScheduleReq>) -> Json<ScheduleResp> {
    let mut s = fission_sched::Scheduler::new(&req.capacities);
    let total_capacity = s.total_available();
    let assignments = s.place(req.count);
    let placed = assignments.iter().flatten().count();
    Json(ScheduleResp {
        placed,
        total_capacity,
        assignments,
    })
}

fn default_trials() -> usize {
    20
}
fn default_k() -> usize {
    256
}

#[derive(Deserialize)]
struct BenchQuery {
    #[serde(default = "default_trials")]
    trials: usize,
    #[serde(default = "default_k")]
    k: usize,
}

#[derive(Serialize)]
struct BenchRow {
    n: usize,
    naive_ess: f64,
    reseal_ess: f64,
    naive_degenerate_frac: f64,
    reseal_degenerate_frac: f64,
}

async fn bench(Query(q): Query<BenchQuery>) -> Json<Vec<BenchRow>> {
    let rows = fission_fork::ess_sweep(&[2, 4, 8, 16], q.trials, q.k, 1234);
    Json(
        rows.into_iter()
            .map(|r| BenchRow {
                n: r.n,
                naive_ess: r.naive_ess,
                reseal_ess: r.reseed_ess,
                naive_degenerate_frac: r.naive_degenerate_frac,
                reseal_degenerate_frac: r.reseed_degenerate_frac,
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt; // for `oneshot`

    async fn body_string(resp: axum::response::Response) -> String {
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let resp = app()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_string(resp).await, "ok");
    }

    #[tokio::test]
    async fn metrics_is_prometheus_text() {
        let resp = app()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(body_string(resp).await.contains("fission_up 1"));
    }

    #[tokio::test]
    async fn schedule_places_across_runners() {
        let resp = app()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/schedule")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"capacities":[2,2],"count":3}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(v["placed"], 3);
        assert_eq!(v["total_capacity"], 4);
    }

    #[tokio::test]
    async fn bench_returns_four_rows_with_naive_ess_one() {
        let resp = app()
            .oneshot(
                Request::builder()
                    .uri("/v1/bench?trials=3&k=64")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        let rows = v.as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0]["naive_ess"], 1.0);
    }
}

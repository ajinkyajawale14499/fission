//! `fission-api` — serve the control-plane HTTP API.

#[tokio::main]
async fn main() {
    let app = fission_api::app();
    let addr = std::env::var("FISSION_API_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("bind FISSION_API_ADDR");
    println!(
        "fission-api listening on {}",
        listener.local_addr().unwrap()
    );
    axum::serve(listener, app).await.expect("serve");
}

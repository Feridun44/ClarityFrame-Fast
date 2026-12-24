use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use tauri::{WebviewUrl, WebviewWindowBuilder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut child = Command::new(if cfg!(windows) { "python" } else { "python3" })
        .current_dir(root)
        .args(["server.py", "--desktop", "--headless"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut address = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut address)?;
    if !address.starts_with("http://127.0.0.1:") {
        return Err("Local server unavailable".into());
    }
    let url = address.trim().parse()?;
    let result = tauri::Builder::default()
        .setup(move |app| {
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("ClarityFrame")
                .inner_size(1180.0, 800.0)
                .disable_drag_drop_handler()
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!());
    drop(child.stdin.take());
    child.wait()?;
    result?;
    Ok(())
}

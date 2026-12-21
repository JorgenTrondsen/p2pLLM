// p2p-node links the engine (node/engine.cpp over llama.cpp), built by scripts/setup.sh into ../build
use std::path::PathBuf;

fn main() {
    let build = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../build");
    println!("cargo:rerun-if-changed=../node/engine.h");
    let Ok(build) = build.canonicalize() else {
        println!("cargo:warning=no ../build: p2p-node won't link (run scripts/setup.sh); the bootstrap and client will");
        return;
    };
    for dir in [build.clone(), build.join("bin")] {
        println!("cargo:rustc-link-arg-bin=p2p-node=-L{}", dir.display());
        println!("cargo:rustc-link-arg-bin=p2p-node=-Wl,-rpath,{}", dir.display());
    }
    println!("cargo:rustc-link-arg-bin=p2p-node=-lp2p-engine");
}

# Vendored Runtime Placeholder

Do not commit `llama.xcframework` here. Provision it locally with:

```bash
make ios-project LLAMA_XCFRAMEWORK=/absolute/path/to/llama.xcframework
```

The setup script creates an ignored symlink named `llama.xcframework` in this directory and then runs XcodeGen. Use an XCFramework built from the official `llama.cpp` source or an official release asset that matches the headers/API expected by the app.

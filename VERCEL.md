# Deploy BinVision to Vercel

Repository: https://github.com/abckids1202/Quasarix-BinVision

The repository includes the editable frontend, actual 12.2 MB trained ONNX model and labelled TACO sample. Training datasets, training runs, ZIP archives, executed notebooks, local hosting credentials, node_modules and built files stay out of Git. Matching ONNX Runtime binaries are generated from the pinned npm package during each build.

## Import the GitHub repository

1. Open https://vercel.com/new and import `abckids1202/Quasarix-BinVision`.
2. Keep **Root Directory** at the repository root (`./`). The tracked `vercel.json` configures the build:
   - Framework: Vite
   - Install command: `npm --prefix frontend ci`
   - Build command: `npm run build`
   - Output directory: `frontend/dist`
   - Node.js: 22.x (specified in the root package.json)
3. No environment variables or API keys are needed. Deploy the `main` branch to Production.
4. Open the production HTTPS URL on your phone, wait for **Detector ready**, then choose **Start camera** and allow camera access. The preview/deployment URL may have Vercel protection depending on your project settings; use a production URL accessible without signing in for the bin demonstration.

The model and source metadata are checked against SHA-256 `a366c938befdf150d5251775473096135de6bd8d85ded3d0d1a78f980486dee4`. A clean Git clone builds without the original `runs/` and `datasets/` directories: it uses the bundled model/sample. On the original training machine, the sync script can still copy those local artifacts when they exist. Keep model, metadata and the expected checksum in sync when intentionally replacing a model.

## Reproduce the hosted build locally

```powershell
git clone https://github.com/abckids1202/Quasarix-BinVision.git
cd Quasarix-BinVision
npm --prefix frontend ci
npm test
npm run build
npm --prefix frontend run preview -- --port 4173
```

This is a static browser app; the model and runtime are served as files, and all camera frames are processed on the device. No serverless inference function, database, secrets, camera upload, or frontend redesign is required.

The existing Sites deployment continues to work independently. Deployment to Vercel does not unpublish it. Training metrics in README.md are historical measured Colab results; they are not browser or physical-bin accuracy claims.

References: https://vercel.com/docs/frameworks/frontend/vite and https://vercel.com/docs/project-configuration/vercel-json.

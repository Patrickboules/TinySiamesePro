# Data download

All raw data goes under `data/raw/` (gitignored). Then run
`uv run python -m src.data.splits --write` (refuses to overwrite existing splits without `--force`; without `--write` it verifies them).

## SOCOFing (Kaggle, needs an API token in `~/.kaggle/access_token`)
```bash
KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token) uv run kaggle datasets download -d ruizgara/socofing -p data/raw/socofing
cd data/raw/socofing && unzip -q socofing.zip && rm -rf SOCOFing/SOCOFing   # zip contains an identical nested copy
```
Expected: `data/raw/socofing/SOCOFing/{Real,Altered/Altered-Easy,-Medium,-Hard}` with 6000 / 17931 / 17067 / 14272 BMPs.

## FVC2002 / FVC2004 DB1-3 B (public)
The zips have no top-level folder and share filenames, so each one **must** go into its own folder:
```bash
for y in 2002 2004; do for d in 1 2 3; do
  mkdir -p data/raw/fvc$y/DB${d}_B
  curl -s -o data/raw/fvc$y/DB${d}_B.zip http://bias.csr.unibo.it/fvc$y/Downloads/DB${d}_B.zip
  unzip -qo data/raw/fvc$y/DB${d}_B.zip -d data/raw/fvc$y/DB${d}_B
done; done
```
Expected: 80 `.tif` per DB (fingers 101-110 x impressions 1-8).

## NIST SD 302 b + d (main training data)
Request access via https://www.nist.gov/itl/iad/image-group/nist-special-database-302 (form; NIST emails a link).
Licence: biometrics research only, no redistribution. Verify and unpack into `data/raw/sd302/`:
```bash
shasum -a 256 sd302d.zip   # 95f5abe5c6b888e0a39320ec9bc2e369806795feb7627ad8bc64edbf713d5626
shasum -a 256 sd302b.zip   # 0e90c09665bd7537594f9d11d726a4ef2d89b311d2ed37fb8c284a9903070fcd
mkdir -p data/raw/sd302 && cd data/raw/sd302 && unzip -q sd302d.zip && unzip -q sd302b.zip
```
Expected: `images/auxiliary/flat/{K,L,M,P}/500/plain/png/` (5,141 PNG) and
`images/baseline/{U,V}/{500,1000}/roll/png/`, `images/baseline/{R,S}/.../slap-segmented/png/`.

## FVC2000 DB1-3 B (extra training)
Same format as FVC2002/2004; 80 tif each. Check the zip sizes, slow downloads truncate:
```bash
for d in 1 2 3; do
  mkdir -p data/raw/fvc2000/DB${d}_B
  curl -s --max-time 600 -o data/raw/fvc2000/DB${d}_B.zip http://bias.csr.unibo.it/fvc2000/Downloads/DB${d}_B.zip
  unzip -qo data/raw/fvc2000/DB${d}_B.zip -d data/raw/fvc2000/DB${d}_B
done
```

## Neurotechnology CrossMatch + UareU (extra training)
`<person>_<finger>_<scan>.tif`; 408 + 520 tif. The server can be slow: resume until the sizes match.
```bash
mkdir -p data/raw/neurotech && cd data/raw/neurotech
for f in CrossMatch_Sample_DB UareU_sample_DB; do   # 37203061 and 59671809 bytes
  curl -sL -C - -o $f.zip https://www.neurotechnology.com/download/$f.zip && mkdir -p $f && unzip -qo $f.zip -d $f
done
```

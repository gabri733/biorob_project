# biorob_project

Simulazioni FEM (FEniCSx / DOLFINx 0.10 + PETSc) per il progetto di Biorobotica.

```
CAD/        modelli SolidWorks (.SLDPRT) ed export STEP
Papers/     bibliografia (i PDF restano in locale, vedi Papers/README.md)
scripts/    script di simulazione FEniCSx
results/    tabelle e report degli sweep (vedi results/README.md); le simulazioni complete sono ignorate da git
environment.yml   ambiente conda con FEniCSx, PETSc (MUMPS), gmsh, ...
run.sh      lancia uno script nell'ambiente giusto, salvando l'output in results/
```

## Setup (Windows + WSL2)

FEniCSx e PETSc non girano nativamente su Windows: si usano dentro WSL2 (Ubuntu).

1. **Installa WSL2 con Ubuntu** (PowerShell come amministratore, poi riavvia se richiesto):

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

   Al primo avvio Ubuntu chiede di creare un utente Linux con password.

2. **Dentro Ubuntu**, installa Miniforge (conda di conda-forge):

   ```bash
   sudo apt update && sudo apt install -y git curl libgl1 libglu1-mesa libxrender1
   curl -fsSL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3.sh -b -p "$HOME/miniforge3"
   "$HOME/miniforge3/bin/conda" init bash
   exec bash
   ```

3. **Clona il repository e crea l'ambiente** (~5-10 minuti):

   ```bash
   git clone https://github.com/<utente>/biorob_project.git
   cd biorob_project
   conda env create -f environment.yml
   conda activate fenicsx
   ```

   Conviene clonare nel filesystem di Linux (`~/...`), che è molto più veloce di `/mnt/c/...`.
   Da Windows la cartella si apre in Esplora risorse con `\\wsl$\Ubuntu-24.04\home\<utente>`.

4. **Verifica**:

   ```bash
   python -c "import dolfinx, petsc4py; print(dolfinx.__version__); from petsc4py import PETSc; print(PETSc.Sys.getVersion())"
   ```

## Eseguire una simulazione

```bash
./run.sh scripts/reference.py        # seriale
./run.sh scripts/reference.py 4      # 4 processi MPI
```

L'output va in `results/reference/`: file `.xdmf` + `.h5` (da aprire in
[ParaView](https://www.paraview.org/download/) su Windows), CSV e grafici PNG.

## Editor

VS Code su Windows con l'estensione **WSL**: da Ubuntu, nella cartella del progetto, `code .`
apre l'editor collegato a WSL. Come interprete Python scegli l'ambiente `fenicsx`.

## Aggiornare l'ambiente

Se cambia `environment.yml`:

```bash
conda env update -f environment.yml --prune
```

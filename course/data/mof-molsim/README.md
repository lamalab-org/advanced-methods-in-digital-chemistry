# MOF CO₂ uptake data (MolSim practical)

From Kevin Jablonka's [ml_molsim repository](https://github.com/kjappelbaum/ml_molsim/tree/0ebed176b972c9ba9ddf7b6e3a4d04eaf3f32409),
file `data/data.csv` at revision `0ebed176b972`, under the MIT licence in `LICENSE-ml_molsim.txt`.

`mofs.csv` keeps all 17,379 structures, the 164 descriptors used in the original
notebook (8 pore-geometry descriptors and 156 summed revised autocorrelation functions, RACs), and three
computed uptakes at 298 K in mmol/g: CO₂ at 16 bar (the practical's target), CO₂ at 0.15 bar, and CH₄ at
65 bar. Values are rounded to six significant digits. The uptakes are grand-canonical Monte Carlo
simulation results, not measurements.
`provenance.json` lists the descriptor groups, column names, and SHA-256 hashes of source and subset.

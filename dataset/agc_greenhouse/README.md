# AGC greenhouse data (3rd Autonomous Greenhouse Challenge)

Greenhouse climate time series of the 3rd Autonomous Greenhouse Challenge,
used as the primary benchmark of the article (Tables 3, 4, 7, S7, S9, S11).
Redistributed here under the original licence, CC BY 4.0.

## Source and licence

A. Petropoulou, B. van Marrewijk, S. Hemming, F. de Zwart, A. Elings,
M. Bijlaard, *3rd Autonomous Greenhouse Challenge: Time-series data on
realized climate with annotated crop lettuce-images*, 4TU.ResearchData,
dataset (2023). doi:10.4121/21960932. Licence: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Please cite this dataset
when reusing the files.

Description of the experiment: A. Petropoulou et al., *Lettuce production in
intelligent greenhouses—3D imaging and computer vision for plant spacing
decisions*, Sensors 23 (6) (2023) 2929. doi:10.3390/s23062929.

Only the `GreenhouseClimate.xlsx` files of the dataset are included here,
unchanged; the control and crop files and the lettuce images are in the
original dataset.

## Experiment

Lettuce was grown hydroponically on nutrient-film-technique gutters in six
greenhouse compartments at Wageningen University & Research, Bleiswijk, the
Netherlands, five operated by the competing teams (`cva`, `digital-cucumbers`, `koala`,
`monday-lettuce`, `veggie-might`) and one as the reference compartment
(`reference`), in two cultivation cycles in 2022. This gives twelve
independent series recorded every 5 min.

| Cycle | Period (hourly series) | Hours per series |
|---|---|---|
| `cycle1` (1st experiment) | 1 Feb – 21 Mar 2022 | 1,153 |
| `cycle2` (2nd experiment) | 2 May – 10/18 Jun 2022 (ends differ by compartment) | 937–1,129 |

## Files

### `raw/<cycle>/<compartment>/GreenhouseClimate.xlsx`
The climate file of each compartment as distributed, one row per 5 min. The
first data row gives the units. Columns used in the article:

| Column | Meaning | Unit |
|---|---|---|
| `Date` | Time stamp | dd-mm-yyyy HH:MM |
| `Tair` | Air temperature | °C |
| `Rhair` | Relative humidity | % |
| `PARin` | Photosynthetically active radiation inside the greenhouse | µmol m⁻² s⁻¹ |

The other columns (CO₂, humidity deficit, vents, lamps, screens, pipe
temperature, and additional sensor readings) are described in the original
dataset.

### `hourly/<cycle>_<compartment>_hourly.csv`
The three variables used, averaged to hourly bins (time stamps rounded to the
nearest 5 min, then hourly means; gaps of up to three hours interpolated), as
read by `HASHIRA-CF/analysis/revision/agc_run.py`. Columns: `timestamp`
(start of the hour), `Tair` (°C), `Rhair` (%), `PARin` (µmol m⁻² s⁻¹). Relative
humidity ranges from 33% to 99% across the series.

## Use in the article

Air temperature is the binary treatment (above or below the training
median), the one-hour-ahead change in humidity is the outcome, and PAR plays
the role of the radiation proxy (the analogue of the UV sensor of the IoT
testbed). Each series is split 80/20 in time order.

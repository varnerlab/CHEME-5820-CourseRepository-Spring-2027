# Library reference

Everything exported by the course library. This page is generated from the
docstrings in `code/src`, so it stays in sync with the code automatically.

```@index
```

```@autodocs
Modules = [VLDataScienceMachineLearningPackage]
Order = [:type, :function, :constant, :macro]
```

## The Hockin–Mann coagulation model

The submodule `HockinMannModel` holds the Hockin–Mann model of the blood coagulation cascade, which
the week 12 notebooks simulate. A notebook calls its functions with the module name in front, for
example `HockinMannModel.simulate(HockinMann2002; TF_concentration = 25e-12)`.

```@autodocs
Modules = [VLDataScienceMachineLearningPackage.HockinMannModel]
Order = [:type, :function, :constant, :macro]
```

## The fed-batch bioreactor simulator

The submodule `FedBatchBioreactor` holds the fed-batch bioreactor of Chinese hamster ovary (CHO)
cells that the bioreactor example and lab of week 12 simulate. A notebook calls its functions with the
module name in front, for example
`FedBatchBioreactor.simulate(p; s₀ = s₀, t_final = 336.0, Δt_save = 1.0)`.

```@autodocs
Modules = [VLDataScienceMachineLearningPackage.FedBatchBioreactor]
Order = [:type, :function, :constant, :macro]
```

## The polymerization reactor simulator

The submodule `ChyllaHaaseReactor` holds the Chylla-Haase semi-batch polymerization reactor that
the labs of weeks 13 to 16 simulate. The operator heats the reactor, feeds monomer, and holds the
reactor temperature within 0.6 K of the setpoint while the reaction releases heat. A notebook calls
its functions with the module name in front, for example
`ChyllaHaaseReactor.simulate(p; feed_schedule = f, minutes = 200.0)`.

```@autodocs
Modules = [VLDataScienceMachineLearningPackage.ChyllaHaaseReactor]
Order = [:type, :function, :constant, :macro]
```

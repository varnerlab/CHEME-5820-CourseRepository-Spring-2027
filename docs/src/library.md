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

## Flexible parts

The simulation of this device also bends wires and foils. Put the parts that bend while the device is used into `flexible` of the contract (`rigid://contract`, `flexible[]`), not into a body: wires, cables, tubes and hoses as `wire`, foils and films as `sheet`. This replaces what is said above about cables and hoses for every one that bends in use: one that runs to a part that moves or that a person moves, one that hangs free between its two ends, a web or a foil that is fed, wound, lifted or laid down.

- What keeps its shape in use stays in the body it is fixed to: hard pipes and tubes (metal, glass, rigid plastic), a cable clipped or laid along its route, a bus bar, a plate or sheet that carries a load, a foil bonded over its whole face to a part.
- Name one part for each wire or foil. The insulation and the core of one wire are one part; its plugs, terminals and clips are not and stay in their bodies.
- Give `ends` or `held_by` only when the documents or the CAD show what holds it; left out, the tool takes the bodies it touches.
- `material` is one of `pvc_wire`, `silicone_tube`, `bare_copper_wire`, `aluminium_foil`, `copper_foil`, `polymer_film`, when the documents or the part names tell it; otherwise null. Do not guess it.
- Mark each as `inferred` with its evidence, as for bodies. Do not ask the person about radius, thickness or length: the tool reads them off the CAD.

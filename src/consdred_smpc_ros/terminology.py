"""Display names for the controllers and external forces in Section VI-B."""

CONTROLLERS = {
    "consdred": "ConsDRED-SMPC",
    "observer": "SMPC + wind estimate",
    "smpc": "SMPC",
    "pd": "PD",
}


def external_force(index):
    """Use the Table III subscript convention in HTML."""
    return f"<i>E</i><sub>f,{index}</sub>"

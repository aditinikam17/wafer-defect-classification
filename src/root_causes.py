"""Linking each pattern back to the fab: what it looks like, why it happens,
and what a process engineer would check first.

These are commonly cited associations, not a diagnosis. In a real fab the
pattern narrows the search; the tool history, lot genealogy and inline
metrology confirm the cause.
"""

ROOT_CAUSES = {
    "Center": {
        "looks_like": "Failures clustered in the middle of the wafer.",
        "physics": (
            "Center-vs-edge non-uniformity in a radially symmetric process. In CVD, the gas "
            "inlet/showerhead geometry and depletion along the flow path change film thickness "
            "with radius. In CMP, the carrier head's zone pressures can over- or under-polish "
            "the center. In spin coating, resist thickness is set by the balance of centrifugal "
            "flow and solvent evaporation, which is most sensitive at the center."
        ),
        "check": ["CVD/ALD thickness radial profile", "CMP head center-zone pressure",
                  "Spin-coat dispense and spin speed", "Etch center-to-edge uniformity"],
    },
    "Donut": {
        "looks_like": "A ring of failures partway between center and edge.",
        "physics": (
            "An annular non-uniformity: something at a specific radius differs. Common culprits "
            "are a heater or lamp zone boundary in thermal processes (RTP, anneal, CVD), a "
            "transition between CMP head pressure zones, or an annular gas distribution or "
            "plasma density feature in an etch chamber."
        ),
        "check": ["Multi-zone heater/lamp calibration", "CMP intermediate-zone pressure",
                  "Showerhead hole pattern / clogging", "Plasma density uniformity"],
    },
    "Edge-Ring": {
        "looks_like": "Failures all the way around the wafer edge.",
        "physics": (
            "The wafer edge sees different conditions than the bulk. In plasma etch the sheath "
            "bends near the edge, changing ion angle and rate (managed with a focus/edge ring "
            "that erodes over time). Gas flow and reactant depletion change at the edge in CVD. "
            "Edges also lose heat faster, and edge-bead removal or bevel residue causes "
            "lithography and contamination issues."
        ),
        "check": ["Etch focus-ring wear / RF hours", "Edge temperature profile",
                  "Edge-bead removal and bevel clean", "Edge exclusion settings in deposition"],
    },
    "Edge-Loc": {
        "looks_like": "Failures in one spot on the edge, not the whole ring.",
        "physics": (
            "A non-symmetric, localized edge problem, which points to something mechanical or "
            "fixed in position: a wafer-handling robot or end-effector contact, clamp or "
            "electrostatic chuck lift-pin marks, the wafer notch region, or a local gas or "
            "pumping-port asymmetry in a chamber."
        ),
        "check": ["Robot / end-effector handling", "Chuck clamp and lift pins",
                  "Notch-orientation correlation", "Chamber pumping-port asymmetry"],
    },
    "Loc": {
        "looks_like": "One clump of failures somewhere inside the wafer.",
        "physics": (
            "A localized event: a particle or flake landing during processing, a localized "
            "chemical residue, a defect on a lithography reticle, or a local hot or cold spot "
            "on the chuck. If the location repeats across wafers, suspect a fixed tool feature; "
            "if it moves around, suspect particles."
        ),
        "check": ["Inline particle inspection maps", "Reticle inspection",
                  "Chuck temperature map", "Whether the location repeats across wafers"],
    },
    "Random": {
        "looks_like": "Failures scattered everywhere with no shape.",
        "physics": (
            "Spatially random defects usually mean randomly arriving particles or contamination: "
            "filter or chemical purity issues, chamber flaking after too many RF hours between "
            "cleans, cleanroom airborne particles, or marginal electrical parameters that fail "
            "randomly at test."
        ),
        "check": ["Chamber clean / PM schedule", "Chemical and gas filter status",
                  "Cleanroom particle counts", "Parametric test (WAT) margins"],
    },
    "Scratch": {
        "looks_like": "A thin line or arc of failures.",
        "physics": (
            "A line means something was dragged across the surface: a large particle or "
            "agglomerated slurry abrasive trapped under the pad during CMP, a damaged pad "
            "conditioner, or mechanical contact during wafer handling or transfer."
        ),
        "check": ["CMP pad and conditioner condition", "Slurry filtration / agglomeration",
                  "Wafer handling and transfer steps", "Post-CMP clean brushes"],
    },
    "Near-full": {
        "looks_like": "Almost every die failed.",
        "physics": (
            "A major excursion rather than a subtle drift: a skipped or repeated process step, "
            "wrong recipe, a tool fault mid-process (RF, vacuum, gas flow), severe misalignment "
            "in lithography, or a test-setup problem (probe card or tester issue)."
        ),
        "check": ["Lot history for skipped/reworked steps", "Tool alarms during processing",
                  "Recipe version", "Probe card / tester setup (re-test the wafer)"],
    },
    "none": {
        "looks_like": "No spatial pattern (few or no failures).",
        "physics": "No systematic process signature. Remaining failures are normal random yield loss.",
        "check": [],
    },
}

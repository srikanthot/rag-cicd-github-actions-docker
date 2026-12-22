"""Write data/corpus.jsonl: synthetic passages from fictional Contoso Energy manuals.

Every value here is invented for this repository. Run it again after editing
the passages; the output is checked in so the service starts without this step.
"""

from __future__ import annotations

import json
from pathlib import Path

from ragservice.chunking import chunk_id

DT = "CE-DT-100_RevC_PadMount_Transformer.pdf"
SG = "CE-SR-210_MV_Switchgear.pdf"
FS = "CE-FS-050_Fuse_Selection_Guide.pdf"
SF = "CE-SF-001_Electrical_Safety.pdf"
GN = "CE-GN-002_Standby_Generator.pdf"

PASSAGES: list[tuple[str, int, str, str]] = [
    # --- pad-mounted transformer ------------------------------------------------
    (
        DT,
        2,
        "1.1 Scope",
        "This manual covers the Contoso CE-DT-100 three-phase pad-mounted distribution transformer, "
        "revision C. It applies to units rated 300 kVA through 1000 kVA with a 13.8 kV or 26.4 kV primary. "
        "Revision C supersedes revision B; revision B values must not be used for new installations.",
    ),
    (
        DT,
        3,
        "1.2 Ratings",
        "Standard kVA ratings are 300, 500, 750 and 1000 kVA. Primary voltages are 13.8 kV delta or 26.4 kV grounded wye. "
        "Secondary voltages are 480Y/277 V or 208Y/120 V. Frequency is 60 Hz. The insulation class is 95 kV BIL for "
        "13.8 kV units and 125 kV BIL for 26.4 kV units.",
    ),
    (
        DT,
        3,
        "1.3 Impedance",
        "Percent impedance at rated kVA is 5.75 percent for the 500 kVA unit, 5.75 percent for the 750 kVA unit and "
        "5.75 percent for the 1000 kVA unit. The 300 kVA unit has an impedance of 4.5 percent. Tolerance on impedance is "
        "plus or minus 7.5 percent of the nameplate value.",
    ),
    (
        DT,
        4,
        "1.4 Oil and tank",
        "The tank is filled with natural ester dielectric fluid. Fluid volume is 180 gallons for the 500 kVA unit and "
        "240 gallons for the 1000 kVA unit. The pressure relief valve opens at 10 psi and reseals at 6 psi. "
        "The tank is rated for 7 psi continuous operating pressure.",
    ),
    (
        DT,
        5,
        "2.1 Bay-O-Net fuse sizes",
        "Bay-O-Net expulsion fuse links for 13.8 kV units: 300 kVA uses a 25 A link, 500 kVA uses a 40 A link, "
        "750 kVA uses a 65 A link and 1000 kVA uses an 80 A link. Each Bay-O-Net fuse is backed by a partial-range "
        "current-limiting fuse rated 125 A.",
    ),
    (
        DT,
        5,
        "2.2 Fuse sizes 26.4 kV",
        "Bay-O-Net expulsion fuse links for 26.4 kV units: 300 kVA uses a 15 A link, 500 kVA uses a 25 A link, "
        "750 kVA uses a 40 A link and 1000 kVA uses a 50 A link. The backup current-limiting fuse for 26.4 kV units "
        "is rated 80 A.",
    ),
    (
        DT,
        7,
        "3.1 Installation clearances",
        "Provide at least 10 feet of clear working space in front of the high-voltage and low-voltage compartment doors. "
        "Keep 3 feet of clearance on the sides and rear of the unit. The concrete pad must be level within 1/4 inch "
        "and extend 6 inches beyond the tank on all sides.",
    ),
    (
        DT,
        8,
        "3.2 Grounding",
        "Bond the tank ground pads to the station ground grid with 4/0 AWG bare copper. The neutral bushing X0 is "
        "bonded to the tank through the removable ground strap. Measured ground resistance must not exceed 5 ohms.",
    ),
    (
        DT,
        9,
        "3.3 Bushing torque",
        "Torque the low-voltage spade terminal bolts to 55 ft-lb. Torque the high-voltage bushing well studs to 15 ft-lb. "
        "Re-check all torques after the first 30 days of service.",
    ),
    (
        DT,
        10,
        "4.1 Insulation resistance test",
        "Before energizing, measure insulation resistance with a 5 kV DC insulation tester for one minute. "
        "Test high voltage to low voltage plus ground, and low voltage to high voltage plus ground. "
        "The minimum acceptable value is 1000 megohms at 20 degrees C. Correct readings to 20 degrees C before comparing.",
    ),
    (
        DT,
        11,
        "4.2 Energization procedure",
        "WARNING: Verify the low-voltage breaker is open before energizing. Energizing under load can cause an arc flash. "
        "Step 1: Confirm the insulation resistance test passed. Step 2: Set the tap changer to the nominal position 3. "
        "Step 3: Close the primary load-break elbows. Step 4: Measure secondary voltage at no load. "
        "Step 5: Close the low-voltage breaker and record the load current.",
    ),
    (
        DT,
        12,
        "4.3 Tap changer",
        "The de-energized tap changer has five positions in 2.5 percent steps: position 1 is plus 5 percent, "
        "position 3 is nominal and position 5 is minus 5 percent. CAUTION: Operate the tap changer only with the "
        "transformer de-energized. Operating it under voltage will damage the contacts.",
    ),
    (
        DT,
        14,
        "5.1 Oil sampling",
        "Take a dielectric fluid sample annually from the drain valve. Test dielectric breakdown strength per ASTM D1816. "
        "The minimum acceptable breakdown voltage is 30 kV at a 2 mm gap. Moisture content must stay below 35 ppm.",
    ),
    (
        DT,
        15,
        "5.2 Maintenance intervals",
        "Inspect the cabinet, gaskets and paint every 12 months. Perform infrared scans of connections every 12 months. "
        "Repeat the insulation resistance test every 36 months or after any through-fault.",
    ),
    # --- switchgear ---------------------------------------------------------------
    (
        SG,
        2,
        "1.1 Ratings",
        "The CE-SR-210 metal-clad switchgear is rated 15 kV maximum, 95 kV BIL, with a 1200 A main bus. "
        "Vacuum circuit breakers are rated 25 kA symmetrical interrupting current and 1200 A continuous. "
        "A 2000 A main bus is available as an option.",
    ),
    (
        SG,
        4,
        "2.1 Racking a breaker",
        "WARNING: Rack breakers only with the breaker open and the compartment door closed. Wear arc-rated PPE as "
        "required by the arc flash label. Step 1: Open the breaker and verify the open indicator. Step 2: Insert the "
        "racking crank. Step 3: Rack from CONNECTED to TEST, then to DISCONNECTED. Step 4: Apply the padlock to the racking port.",
    ),
    (
        SG,
        5,
        "2.2 Remote racking",
        "Use the remote racking device whenever it is available. The operator must stand at least 20 feet from the "
        "switchgear front while the device is racking.",
    ),
    (
        SG,
        7,
        "3.1 Vacuum interrupter wear",
        "Check contact erosion with the wear indicator at every maintenance visit. Replace the vacuum interrupter when "
        "contact wear reaches 3 mm. Perform a vacuum integrity test with 36 kV AC for one minute.",
    ),
    (
        SG,
        8,
        "3.2 Maintenance intervals",
        "Exercise each breaker by tripping and closing it every 12 months. Clean and inspect the bus and insulators "
        "every 36 months. Measure contact resistance; the maximum allowed is 50 micro-ohms per pole.",
    ),
    (
        SG,
        9,
        "3.3 Control power",
        "Control power is 125 V DC from the station battery. The breaker closing spring charges in 6 seconds or less. "
        "The trip coil operates between 70 V and 140 V DC.",
    ),
    # --- fuse selection guide -----------------------------------------------------
    (
        FS,
        3,
        "1.1 Fuse types",
        "Expulsion fuses interrupt by gas pressure from the fuse tube and vent hot gas; they are used outdoors. "
        "Current-limiting fuses interrupt within the first half cycle and limit let-through energy; they are used "
        "indoors and inside pad-mounted equipment.",
    ),
    (
        FS,
        4,
        "1.2 E-rated fuses",
        "E-rated current-limiting fuses up to 100E carry 100 percent of rating continuously and melt in 300 seconds "
        "at 200 to 240 percent of rating. Fuses above 100E melt in 600 seconds at 220 to 264 percent of rating.",
    ),
    (
        FS,
        6,
        "2.1 Transformer fuse sizing",
        "Size the primary fuse to carry 140 to 200 percent of transformer full-load current, to ride through inrush of "
        "12 times full-load current for 0.1 seconds, and to clear before the transformer damage curve.",
    ),
    (
        FS,
        7,
        "2.2 Coordination",
        "Maintain a coordination time interval of at least 0.3 seconds between a fuse and the upstream relay. "
        "Between two fuses in series, the total clearing curve of the downstream fuse must stay below 75 percent of "
        "the minimum melt curve of the upstream fuse.",
    ),
    (
        FS,
        8,
        "2.3 Replacing fuses",
        "WARNING: Replace fuses only with the circuit de-energized and tested for absence of voltage. Replace all three "
        "fuses when one fuse in a three-phase set has operated, because the others may be damaged.",
    ),
    # --- safety -------------------------------------------------------------------
    (
        SF,
        3,
        "1.1 Approach boundaries",
        "For 13.8 kV equipment the limited approach boundary is 5 feet and the restricted approach boundary is 2 feet 2 inches. "
        "For 26.4 kV equipment the limited approach boundary is 6 feet and the restricted approach boundary is 2 feet 7 inches.",
    ),
    (
        SF,
        4,
        "1.2 Arc flash PPE",
        "PPE category 2 requires arc-rated clothing of at least 8 cal/cm2, an arc-rated face shield and balaclava, "
        "hard hat, safety glasses, hearing protection, leather gloves and leather footwear. PPE category 4 requires at "
        "least 40 cal/cm2 and an arc flash suit hood.",
    ),
    (
        SF,
        5,
        "2.1 Lockout tagout",
        "Step 1: Notify affected workers. Step 2: Open the disconnecting device. Step 3: Apply your personal lock and tag. "
        "Step 4: Release stored energy. Step 5: Test for absence of voltage with a rated meter, testing the meter on a "
        "known source before and after. Step 6: Apply temporary protective grounds where required.",
    ),
    (
        SF,
        6,
        "2.2 Voltage testing",
        "Use a voltage detector rated for the system voltage. For 13.8 kV and 26.4 kV systems, use a hot-stick mounted "
        "proximity detector and confirm it on a known live source before and after the test.",
    ),
    (
        SF,
        7,
        "3.1 Confined spaces",
        "Vaults and manholes are permit-required confined spaces. Test the atmosphere for oxygen, flammable gas and "
        "toxic gas before entry. Oxygen must be between 19.5 and 23.5 percent.",
    ),
    # --- standby generator --------------------------------------------------------
    (
        GN,
        2,
        "1.1 Ratings",
        "The CE-GN-002 standby generator set is rated 500 kW at 0.8 power factor, 480Y/277 V, 60 Hz, 1800 rpm. "
        "Fuel is ultra-low sulfur diesel. Full-load fuel consumption is 36 gallons per hour.",
    ),
    (
        GN,
        3,
        "2.1 Weekly test",
        "Run the generator weekly for 30 minutes at no load, and monthly for 30 minutes at not less than 30 percent of "
        "nameplate rating. Record oil pressure, coolant temperature and battery voltage.",
    ),
    (
        GN,
        4,
        "2.2 Transfer switch",
        "The automatic transfer switch starts the generator 3 seconds after loss of utility voltage and transfers the "
        "load within 10 seconds. Retransfer to utility occurs after a 5 minute stable-voltage delay.",
    ),
    (
        GN,
        5,
        "3.1 Maintenance",
        "Change engine oil and filters every 250 running hours or 12 months. Replace coolant every 3 years. "
        "Load-bank test the set at 75 percent load for 2 hours every 12 months.",
    ),
]


def main(out: Path = Path("data/corpus.jsonl")) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple[str, int], int] = {}
    with out.open("w", encoding="utf-8") as fh:
        for source, page, section, content in PASSAGES:
            i = seen.get((source, page), 0)
            seen[(source, page)] = i + 1
            row = {
                "chunk_id": chunk_id(source, page, i),
                "source_file": source,
                "page": page,
                "section": section,
                "content": content,
            }
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(PASSAGES)} passages to {out}")


if __name__ == "__main__":
    main()

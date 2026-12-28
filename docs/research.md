# Research (dated notes)

Research notes behind the product's positioning. Checked December 2026.
Each line is a finding with its source; nothing here is a claim about the
code.

## Market — diagnostics and asset performance

Funded platforms already sell renewable SCADA analytics: Power Factors
(Unity), GreenPowerMonitor (DNV), Univers (Bazefield), 3E (SynaptiQ),
IBM Maximo Renewables (Prescinto), Fluence (Nispera), Clir Renewables,
SkySpecs, ONYX Insight, AMMP. They sell to IPPs, utilities and large asset
managers. (Google Search results, Dec 2026: vendor comparisons and
Gartner/SourceForge listings.)

**Implication:** do not compete on breadth of fleet management. Compete on
the report an operator can produce in one command and hand to a lender,
board or contractor.

## Market — forecasting

ENFOR (WindFor), Solcast (DNV), Meteomatics, DNV Veracity, AleaSoft,
Amperon. Quote-based enterprise pricing, scaled by installed MW. A
Meticulous Research estimate puts the renewable-energy forecasting
software market at roughly USD 0.67 bn in 2026, growing at about 12.5%
per year to 2036. (Search result summaries, Dec 2026.)

**Implication:** forecasting is sold on measured skill on the buyer's own
asset. No benchmark, no sale. The skill gate is the honest differentiator.

## Free and open tools that define the baseline

- NREL OpenOA — wind operational assessment (AEP, losses, uncertainty).
- pvlib-python — PV physics, transposition, performance ratio.
- windpowerlib — weather-to-feed-in wind modelling.
- ODS-E — open data schemas for energy telemetry.
- NREL PVDAQ, NREL WIND Toolkit, OPSD, ENTSO-E — public datasets.
- Open-Meteo — hourly weather (CC-BY-4.0, non-commercial; keep isolated
  behind an optional adapter).

## Reporting norms — what serious reports contain

IEC 61724 performance ratio, ASTM E2848/E2939 capacity tests, weather-
corrected PR, loss attribution, availability and O&M response, and an
explicit **data-quality confidence level**. Independent engineers reject
reports that lack these. (REIG Solar, Clearspot, TÜV Rheinland, and 2026
independent-engineering practice notes surfaced in search.)

**Implication:** leading with a Trust grade is not decoration — it is what
the audience is trained to look for first.

## The Africa / Nigeria angle

- C&I solar: Daystar Power, Starsight Energy (Sun Africa), Arnergy.
- Mini-grids: Husk Power Systems (hundreds of sites planned across
  Nigeria/Sub-Saharan Africa).
- Local O&M training and performance-ratio studies are appearing (2026
  Nigerian training providers and academic PV performance papers).

**Implication:** solar is the local wedge; wind is negligible in Nigeria
and sells to Europe/US/India remotely. Hydro exists but has no public
dataset and no obvious buyer — keep the schema, do not sell it.

## Naming

"Colophon" was taken by the HTML-to-PDF repo. Candidates checked for
collision in renewable analytics (Dec 2026): Almanac, Vane, Datum,
Nameplate. **Almanac** chosen: a recurring publication that tells you what
the season will bring and how to read it — the same job as the report.

## What this research decided

1. Lead with the report, not a platform: one command, one file, five
   blocks (Trust → Performance → Findings → Forecast → Proof).
2. Compete on trust signals: data-quality grade, plain-English causes,
   skill gate, verifiable proof block.
3. Do not chase fleet management, live SCADA connectors, or day-ahead
   NWP in the first version.
4. Publish real benchmark numbers before any accuracy claim.

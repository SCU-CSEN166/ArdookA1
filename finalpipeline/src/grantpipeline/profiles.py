PROFILES = {
    "ardook": (
        "Ardook is a women-led social enterprise and for-profit impact venture based in "
        "Yerevan, Armenia and expanding to Georgia. We provide equipment, training, and "
        "courier logistics so mothers of children with disabilities and single mothers can "
        "earn stable income from home providing professional laundry services to households "
        "and B2B clients, advancing UN SDGs 8 and 10 and sustainable packaging."
    ),
    "ardook_data": (
        "Ardook Data is a U.S.-based, woman-founded, early-stage for-profit technology "
        "startup (pre-revenue, under $75K annual revenue, active website, validated offering) "
        "providing real-world household video and sensor data for robotics and physical AI R&D, "
        "recorded by home-based operators from marginalized communities. Seeking equity-free "
        "startup grants, women-founder pitch competitions, AI-for-good prizes, and cloud/GPU "
        "credits (AWS Activate, NVIDIA Inception)."
    ),
}
PROFILES["combined"] = (
    f"COMBINED ORGANIZATION PROFILE:\n"
    f"1) U.S. Tech Startup Branch — {PROFILES['ardook_data']}\n"
    f"2) Armenia/Georgia Social Enterprise Branch — {PROFILES['ardook']}"
)

def resolve_profile(profile_arg: str | None) -> str:
    if not profile_arg:
        return PROFILES["combined"]
    key = profile_arg.strip().lower()
    return PROFILES.get(key, profile_arg)


from utils.data_loader import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_satisfaction_proxy,
)

engagement = load_customer_features()
experience = load_experience_features()
segments = load_experience_segments()
satisfaction = load_satisfaction_proxy()

print("Engagement:", engagement.shape)
print("Experience:", experience.shape)
print("Experience segments:", segments.shape)
print("Satisfaction proxy:", satisfaction.shape)

print("\nAll datasets loaded successfully!")

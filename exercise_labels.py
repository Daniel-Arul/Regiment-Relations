label_to_num = {
    "pullups":1,
    "pushups": 2,
    "nothing": 0,
    "squats": 3,
}

num_to_label = {
    10: "Pull up: Down",
    11: "Pull up: Up",
    20: "Push up: Down",
    21: "Push up: Up",
    30: "Squat: Down",
    0: "Nothing"
}

sequences = {
    "Pull-ups": [10,11,10],
    "Push-ups": [21,20,21],
    "Squats": [0,30,0]
}

state_thresholds = {
    0: 0.8,
    10: 0.8,
    11: 0.85,
    20: 0.8,
    21: 0.8,
    30: 0.8,
    31: 0.8,
}

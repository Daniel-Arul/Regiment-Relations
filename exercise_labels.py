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
    "Push-ups": [20,21,20],
    "Squats": [0,30,0]
}
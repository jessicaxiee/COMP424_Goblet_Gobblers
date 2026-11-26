# Notes and Feedback from TA Check-in

### Game Comprehension Assessemet
We understand the game, its goal, its termination, etc


## Our agent idea:

### Minimax:
- Assume. We are playing the move best for us. Opponent will play the move best for them.

### IDS:
- We were initially hesitating between based on time vs moves.

- We went with moves

**TA FEEDBACK ON THE MATTER**

- We should try with **time**

- If we opt our search in specific ways, then max depth will change —> we should optimise it against time.
- We should go with the time limit.
- Returns early if you get to winning states.

### Heuristic
- Defining a heuristic too strict can be suboptimal
- Set you find valuable for your agent to find may make it focus on the wrong thing instead on the end goal which is winning.
- If have a strategy, try It out the heuristic and see



### Discussion about optimisations
- No for actual neural network

### Other
- **Memory:** we have not looked into how much we use. No bonus for using less.

- What our agent does if we go over 2 seconds: strikes



## Testing: 

### Our benchmark
- We will test it by playing against it manually
- Play our agent against the provided agents
- Play our agent against its own previous versions.

## Evaluation
Playing against other students:
- Not ranking based
- It is point based (eg. Two teams with same point, instructos do not need how to choose between the two.)

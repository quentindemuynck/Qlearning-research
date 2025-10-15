Note: the repo got removed so I had to move it that is why I only have 1 comit!

# Q-Learning Research

This is a personal project for my Gameplay Programming subject at DAE.  
Our task was to create a research project related to AI in games.  
At first, I wasn’t sure what to focus on, but after coming across this [YouTube video](https://www.youtube.com/watch?v=MI8ByADMh20&ab_channel=MarcusKoseck), I started looking into Q-learning (I watched five seconds thought it was cool and closed the video and did other research). I was a bit worried it might be out of scope, but after some research, I found it was actually super simple!

## What is Q-learning?

Q-learning is a type of reinforcement learning algorithm used in artificial intelligence. It's designed to help an agent learn how to make decisions by interacting with an environment and receiving feedback in the form of rewards or penalties.
The goal of Q-learning is to find the optimal set of actions that maximizes the total reward over time. It does this by learning a **Q-value** for each action in a given state, which estimates the expected future rewards of taking that action.
Q-learning is **model-free**, meaning it doesn't need to know anything about how the environment works beforehand. Instead, it learns purely through experience.

## Q-learning core formula

Q(s,a) = Q(s,a) + α * (r + γ * max(Q(s',a')) - Q(s,a))

Where:  
- `s` is the current state  
- `a` is the action taken  
- `r` is the reward received  
- `s'` is the new state  
- `α` (alpha) is the learning rate  
- `γ` (gamma) is the discount factor

### Explaining the Q-learning Formula

This formula updates the Q-value (quality) of taking action `a` in state `s`. Here’s what each part means:

- **Q(s, a)**: The current estimated value of doing action `a` in state `s`.
- **α (alpha)**: The learning rate (between 0 and 1). This controls how much new information overrides old information.
- **r**: The reward received after taking action `a` in state `s`.
- **γ (gamma)**: The discount factor (also between 0 and 1). This determines how much future rewards are taken into account — a higher value means the agent cares more about future rewards.
- **max(Q(s', a'))**: The maximum Q-value for the next state `s'`, across all possible actions. This represents the best expected future reward from the new state.

This difference — (r + γ * max(Q(s', a')) - Q(s, a)) - is called the **temporal difference error**. It shows how far off our current estimate is from the new experience.
Over time, the Q-values improve and the agent learns the best actions to take in each situation.

I kniw this formula seems rather complicated am I right? But I am going to be honest seeing just this formula is still confusing, I understand it better by just the explanation, so let me just do that now!

### Human-Friendly Explanation of the Q-Learning Formula

We're updating what we think is the **"goodness"** of doing a certain action in a certain situation.

To do that, we:
1. **Start with what we already believe** about how good that action is in this situation. // I started with all zeros, but many tutorials use random values (based on the enviromnent) to encourage exploration.
2. Then we **nudge that belief** in the direction of what actually happened — specifically:
   - We look at the **reward** we just got.
   - We also consider how good things might be **in the next situation**, assuming we make the best possible move there.
3. Finally, we **scale that nudge** by a **learning rate** — a number that controls how quickly we update our beliefs.

**In short:**

> We’re improving our estimate of how good an action is by blending our old guess with new experience about what actually happened and what could happen next.

### What if the Agent Learns a Less Optimal Way?

Sometimes the agent might learn how to solve a problem, but not in the best or most efficient way.  
To avoid this, we need to make sure the agent doesn’t get stuck always doing what it *thinks* is best too early.

This is where **exploration** and **exploitation** come in:

- **Exploitation** means the agent chooses the action it currently believes gives the best result.
- **Exploration** means the agent occasionally tries a random action to discover possibly better paths.

By allowing some exploration (usually with a small chance), the agent can stumble upon better solutions.  
Over time, as it learns more, we reduce the amount of exploration and let it exploit what it has learned.

This balance helps the agent eventually find the **most optimal** path to the goal.


## How a Q-Table looks like
This is one of my Q-Tables at this point in time:

```python
[
  [
    0.7350918906249968,
    0.7737809374999971,
    0.7737809374999971,
    0.7350918906249968
  ],
  [
    0.7350918906249968,
    0.0,
    0.8145062499999975,
    0.7737809374999971
  ],
  [
    0.7737809374999971,
    0.857374999999998,
    0.7737809374999971,
    0.8145062499999975
  ],
  [
    0.8145062499999975,
    0.0,
    0.773598169182843,
    0.7736146633872159
  ],
  [
    0.7737809374999971,
    0.8145062499999975,
    0.0,
    0.7350918906249968
  ],
  [
    0.0,
    0.0,
    0.0,
    0.0
  ],
  [
    0.0,
    0.9024999999999985,
    0.0,
    0.8145062499999975
  ],
  [
    0.0,
    0.0,
    0.0,
    0.0
  ],
  [
    0.8145062499999975,
    0.0,
    0.857374999999998,
    0.7737809374999971
  ],
  [
    0.8145062499999975,
    0.9024999999999985,
    0.9024999999999985,
    0.0
  ],
  [
    0.857374999999998,
    0.9499999999999991,
    0.0,
    0.857374999999998
  ],
  [
    0.0,
    0.0,
    0.0,
    0.0
  ],
  [
    0.0,
    0.0,
    0.0,
    0.0
  ],
  [
    0.0,
    0.902480239056435,
    0.9499999999999991,
    0.8573692553931744
  ],
  [
    0.9024999999999985,
    0.9499999999999991,
    0.9999999999999996,
    0.9024999999999985
  ],
  [
    0.0,
    0.0,
    0.0,
    0.0
  ]
]

```
So as you can see here, each array of 4 numbers represent a state and the numbers represent how "good" action would be in that state,
in this case there are always 4 possible actions and there are 16 states.

#### Why are there 0's in some states?
In this case it is because those are states which arent possible to be in.
As you will see in next example, those are the tiles which are lakes, if you are in that state you lost  and can't perform an action.
So in general it just means the player hasn't been in that state yet.

Ofcourse this doesn't tell much I just liked to show this in here lets get into actual visualization.

### Different environments I tested it in

#### Frozen  lake

states: every possible tile on this grid
actions: moving in each direction

![ScreenRecording2025-06-02221006-ezgif com-video-to-gif-converter](https://github.com/user-attachments/assets/7327eb07-e3ca-4eb3-869b-e7ab1f111b20)

as you can see here he didn't learn the most optimal path, but he learned to get there!
What if i run him again (with his saved knowledge and start with a higher randomizer?

![ScreenRecording2025-06-02221530-ezgif com-video-to-gif-converter](https://github.com/user-attachments/assets/7d2c84ad-3939-4485-9a78-042bba982371)

Yes! now he is doing better!
So after letting him train enough times he will automatically figure out the best solution possible.

Notice how on the graphs, the min is all the way at the bottom and max all the way at the top,
that is because I log each 100 episodes and in this environment you get 1 point for surviving and 0 for jumping in a 
lake.
So the min and max each 100 episodes are almost always 0 and 1

### Mountain car

actions: move left or right and do nothing

This becomes more complex already because:
the states are : every possible velocity at a certain position.
This means that there would be close to infinite states!

![ScreenRecording2025-06-02222703-ezgif com-video-to-gif-converter](https://github.com/user-attachments/assets/efbcc747-3026-4b7e-b2e3-124c8d7357a9)

#### Discretizing the State Space

To manage the state space effectively, I **discretize** it.

This means I split continuous values (like position and velocity) into a fixed number of buckets or intervals.  
In this case, I divide **both position and velocity into 20 bins** each. That gives a Q-table of size **20 × 20**, since every position can be paired with every velocity.

I determine the range of each bin based on the **minimum and maximum** values of position and velocity.  
For example, if velocity ranges from 0 to 4, then each bin covers a range of 0.2. Any velocity within `0.0–0.2` would map to the first bin, and so on.

I do the same for position.  
This helps the learner generalize better and **learn faster**, even though the Q-table is still quite large and needs a fair amount of training.

#### Graph

Here is a graph showing the average, the minimus and maximum reward each times logged

![rewardOverTime-ezgif com-video-to-gif-converter](https://github.com/user-attachments/assets/ac533365-38d9-4b0d-a20e-dcc8f001ea6b)


Note: it is bumping up very fast as I put the logging on a rather high amount for the sake of this demonstration.


## Simple Restrictions in Q-Learning

Q-learning is powerful, but it has some limitations:

- **Discrete State/Action Spaces**: It works best when states and actions are discrete. For continuous spaces, you need to discretize or use function approximation.
- **Exploration vs. Exploitation**: If the agent doesn't explore enough (e.g., via ε-greedy strategy), it might miss better solutions.
- **Large State Spaces**: The Q-table can get huge if there are too many states, making it memory-intensive and slow to learn.
- **Static Environments**: Q-learning assumes the environment doesn’t change. It struggles with non-stationary or dynamic environments.

These are important to consider when designing or applying Q-learning.
So in general Q-learning only works well in simple environments.

## How to use!

## How to Use

1. **Clone the project**

   ```bash
   git clone https://github.com/your-username/your-project.git
   cd your-project
   ```

2. **Set up a virtual environment (optional but recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the project**

   ```bash
   python main.py
   ```

## Sources

- [Q-Learning Tutorial by Sentdex (YouTube)](https://www.youtube.com/watch?v=yMk_XtIEzH8&list=PLQVvvaa0QuDezJFIOU5wDdfy4e9vdnx-7&ab_channel=sentdex)
- [Q-Learning Visualized by Marcus Koseck (YouTube)](https://www.youtube.com/watch?v=MI8ByADMh20&ab_channel=MarcusKoseck)
- [Q-Learning in Python – GeeksforGeeks](https://www.geeksforgeeks.org/q-learning-in-python/)
- [Q-Learning – Wikipedia](https://en.wikipedia.org/wiki/Q-learning)
- [Q-Learning – TutorialsPoint](https://www.tutorialspoint.com/machine_learning/machine_learning_q_learning.htm)



# Weekly Summary
This is a weekly summary of what I have done, ideas I've had and other things I
want to remember. It's a place to reflect on the week and to look forward to the
following week.

## Week 2 - 2025-04-07
This week got a little disturbed by family visiting. However, I started to code
the environment for the reinforcement learning algorithm. Furthermore, I decided
on the dispatching rules to use. I found it quite hard to find good dispatching
rules that soley focus on makespan, however I believe I have found good ones
now. Lastly, I also tried and found a way of simulating the schedules that are
generated. The idea is quite simple, I will randomly modify the processing times
within some range. Then I will use one of the measures from the literature,
right now I used a CDF inspired metric, that is quite nice. The next week I will
try and make a start on the basic deep RL methods, after which I will train one
to completion and use to generate the data for the machine learning model to
predict the robustness score (likely the CDF inspired metric).

I did have a slight change of mind in the way that I am going to do things. The
idea remains the same, but the only difference is that the machine learning
model will not be part of the policy improvement, but rather part of the reward
function. This way is more appropiate since it otherwise becomes impossible for
the RL algorithm to know what a robust schedule is. However, and this is what I
hope is cruical, we can start with the paramaters from the normal and use them
to have a good baseline of how to find _tight_ schedules.

## Week 1 - 2025-03-31
This week I've focused on reviving my knowledge of the JSSP. I decided to start
working on the literature review and something of a start for the introduction.
Although the focus on the (written) literature review is on the background of
the JSSP, I've also researched further into deep reinforcement learning. My
initial reaction, after having spent a few days looking at the literature, is
that it can be very complex to get a working model. Furthermore, I believe that
I have a framework for the model. Currently, the idea is outlined at the bottom.
Next week I hope to finish (for the time being) the robustness literature
review part. Additionally, I would like to refine the framework, more
specifically summarise the surrogate measures and the state representation for
the reinforcement learning model (which also depends on the framework). Perhaps
also set up the environment for the JSSP, so that in later weeks I can easily
start developing the model.

1. Train a (pre) deep reinforcement learning model (call this the `pre-model`) on 
   randomly generated JSSP, so that transfer learning can be used, and we are 
   not limited to a specific number of jobs and machines. The state will be 
   summaries of the current state, with maybe some specific information being 
   able to be passed through. (This will likely be a deep Q-learning model)
2. For each episode that the `pre-model` is trained on save the steps and create
   training data on it. We evaluate the full schedule and measure the robustness
   meaning how sensitive the schedule is to changes in the environment. Likely
   this will be doing multiple simulations with different processing times and
   see the resulting difference in makespan. We then train the 
   `predicting-model` on parts of the schedule and the surrogate measures that
   we can observe at each step on the final schedule.
3. We combine the `pre-model` and `predicting-model` into a single deep
   reinforcement learning model (call this the `full-model`). We use and freeze
   the `pre-trained` and `predicting-model` as inputs for in the final deep
   reinforcement learning model.

 ```
 ┌───────────────────────┐         ┌──────────────────────┐ 
 │                       │         │                      │ 
 │ State representation  │         │  Surrogate Measures  │ 
 │                       │         │                      │ 
 └──────────┬────────────┘         └───────────┬──────────┘ 
            │                                  │            
            │                          ┌───────▼────────┐   
       ┌────▼─────┐                    │Neural Net or   │   
       │Neural Net│                    │Machine learning│   
       └────┬─────┘                    │model           │   
            │                          └───────┬────────┘   
            │                                  │            
            │                                  │            
        ┌───▼───┐                          ┌───▼──────┐     
        │Q-value│                          │Robustness│     
        └───┬───┘                          └───┬──────┘     
            │                                  │            
            │                                  │            
            │         ┌───────────────┐        │            
            └─────────►Fully Connected◄────────┘            
                      │     Layer     │                     
                      └───────┬───────┘                     
                              │                             
                              │                             
                          ┌───▼───┐                         
                          │Q-value│                         
                          └───────┘                         
```

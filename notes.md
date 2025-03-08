* Borta dent 22 - 26, 
* Överlag möten fysiskt
* 



13 march 16.00, 30 min -- Möte
- Skriv ett utkast för proposal






# What to do before next meeting

- [ ] Start writing thesis proposal
 - [ ] What type of robustness should we consider
  - Are we considering dynamic robustness, i.e. generating a new 
    schedule as new things comes out.
    - 1. We take a model that already exists (prefferably a reinforcement) and train it
         in a way that it can easily adapt to something happening on the day. This should
         be something that is quick. Thus if the reinforcement agent is trained well it
         should instantly try to make the changes with as few changes from the previous
         schedule as possible.
    - 2. 

  - Are we considering classical robustness, i.e. uncertainty in
    the processing times, or machine availability.
    - 1. We can extend some existing model using some type of meta heuristic
         and then extend it with people assignment. Say we have a pool of 
         20 people, and 40 machines. Who should operate which ones, not everyone
         can operate every type of machine. What happens if someone does not show
         up on the day, due to sickness?
    - 2. (I don't like) We can create a new reinforcement learning heuristic that will consider
         more restrictions.

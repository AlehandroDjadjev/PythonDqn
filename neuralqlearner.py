import torch
import torch.nn as nn
import convnet
from atarienv import create_env, ParallelEnvironments
import torch.optim as opt
import numpy as np
from pathlib import Path
from evaluation_video import EvaluationVideo
from training_logger import TrainingLogger, log_evaluation, load_checkpoint_score, save_checkpoint_score

class Enviroment():
    def __init__(self):
        #create atari env
        self.env = create_env(render=False)
        self.state, self.info = self.env.reset()
        self.fire_action = self.env.unwrapped.get_action_meanings().index("FIRE")

    def waiting_for_serve(self):
        #Breakout RAM: byte 101 is zero when no ball is in play; byte 94is the initial countdown during which FIRE cannot launch a ball.
        ram = self.env.unwrapped.ale.getRAM()
        return ram[101] == 0 and ram[94] == 0

    def getnextstate(self,action):
        #get resulting state from given action
        next_state, reward,terminated,truncated,info = self.env.step(action)

        if terminated or truncated:
            self.state, self.info = self.env.reset()
        else:
            self.state = next_state
        return next_state, reward,terminated,truncated,info
    def getactioncount(self):
        return self.env.action_space.n
    def reset(self):
        return self.env.reset()

class Replay():
    def __init__(self,s,a,r,s2,terminated,truncated):
        self.s = s
        self.a = a
        self.r = r
        self.s2 = s2
        self.terminated = terminated
        self.truncated = truncated
class GPUReplay():
    #batch transitions simeltaniosly to reduce inference overhead
    def __init__(self,capacity,device):
        self.capacity = capacity
        self.device = device
        self.replays1 = torch.empty(self.capacity,4,84,84,dtype=torch.uint8,device=self.device)
        self.replays2 = torch.empty(self.capacity,4,84,84,dtype=torch.uint8,device=self.device)
        self.replaya = torch.empty(self.capacity,dtype=torch.long,device=self.device)
        self.replayr = torch.empty(self.capacity,dtype=torch.float32,device=self.device)
        self.replayended = torch.empty(self.capacity,dtype=torch.bool,device=self.device)
        self.replays = 0
    def newreplay(self,s,a,s2,r,terminated,truncated):
        replayindex = self.replays % self.capacity
        self.replays1[replayindex].copy_(torch.from_numpy(s))
        self.replaya[replayindex] = a
        self.replays2[replayindex].copy_(torch.from_numpy(s2))
        self.replayr[replayindex] = r
        self.replayended[replayindex] = terminated or truncated
        self.replays += 1

    def newreplays(self,s,a,s2,r,terminated,truncated):
        count = len(a)
        if not 0 < count <= self.capacity:
            raise ValueError("Replay insertion must fit in the buffer.")
        start = self.replays % self.capacity
        first = min(count, self.capacity - start)
        #batch the data you've received into tensors on the gpu for smaller trasnfer latency
        sources = (
            torch.from_numpy(np.stack(s)),
            torch.tensor(a, dtype=torch.long),
            torch.from_numpy(np.stack(s2)),
            torch.tensor(r, dtype=torch.float32),
            torch.from_numpy(np.logical_or(terminated, truncated)),
        )
        destinations = (self.replays1, self.replaya, self.replays2,
                        self.replayr, self.replayended)

        for destination, source in zip(destinations, sources):
            destination[start:start + first].copy_(source[:first])
            if first < count:
                destination[:count - first].copy_(source[first:])
        self.replays += count

    def sampleminibatch(self,minibatchsize):
        replayindex = torch.randint(0,min(self.replays,self.capacity),(minibatchsize,),device=self.device)
        return self.replays1[replayindex],self.replaya[replayindex],self.replays2[replayindex],self.replayr[replayindex],self.replayended[replayindex]
        
            
               


class Qlearning():
    def __init__(self,outputdir,rundircount):
        self.envcount = 8
        self.enviroments = ParallelEnvironments(self.envcount)
        self.device = "cuda"
        self.actions = self.enviroments.actions
        self.targetnet = convnet.ConvNet(actions=self.actions).to(device=self.device)
        self.onlinenet = convnet.ConvNet(actions=self.actions).to(device=self.device)
        self.epsilon = 1
        self.step = 0
        self.gamma = 0.99
        self.trainingsteps = 1000000
        self.epsilondecaystart = 50000
        self.replay = GPUReplay(self.epsilondecaystart,self.device)
        self.lr = 0.0001
        self.momentum = 0.001
        self.minibatchsize = 128
        self.targetsync = 10000
        self.outputdir = outputdir
        self.rundir = f"{self.outputdir}/runs/run{rundircount}"
        self.jsonlogsdir = f"{self.rundir}/logs/evals"
        self.weigthdir = f"{self.outputdir}/weights"
        self.optim = opt.Adam(self.onlinenet.parameters(),self.lr,fused=True)
        self.gradclippingmaxnorm = 4
        self.serve_wait_penalty = 0.02
        self.eval_video_seconds = 120
        self.eval_video_fps = 15
        self.replaylength = 0
        self.reward_print_interval = 1000
    
    def getqupdate(self, args):
        #convert state info back to floats which the neural net can process
        ts1, a, ts2,r, terminatedortruncated = args
        ts1 = ts1.float().div_(255)
        ts2 = ts2.float().div_(255)
        #get model predictions for the given transition action
        q = self.onlinenet(ts1).gather(1,a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
        #get target model predictions for resulting state max a value
            q2 = self.targetnet(ts2).amax(dim=1)
            y = r + (self.gamma * q2) * (~terminatedortruncated)
    
        return y, q

    
    def percieve(self):
        #sample new transitions
        sunit8 = self.enviroments.state
        with torch.no_grad():
            e = torch.rand(1) < self.epsilon
            if(e):
                #random action for exploration
                a = torch.randint(0, self.actions,(self.envcount,)).tolist()
            else:
                #greedy policy
                with torch.no_grad():
                    s = torch.from_numpy(sunit8).to(self.device).float().div_(255)
                    a = self.onlinenet(s).argmax(dim=1).tolist()
        #order created transitions into a batch
        s2, rewards, terminated, truncated, missed_serve = self.enviroments.step(a)
        game_reward = rewards.tolist()
        terminatedlist = terminated.tolist()
        truncatedlist = truncated.tolist()
        #this is so that the model gets punished if it deosn't shoot out a new ball when there's no ball on the screen
        r = (rewards - self.serve_wait_penalty * missed_serve).tolist()
        return sunit8, a, s2, r, terminatedlist, truncatedlist, game_reward

    
    def train(self):
        #check if there are existing weights to load
        maxrmean = float("-inf")
        checkpoint = Path(self.weigthdir) / "onlinenetbest.pt"
        if checkpoint.is_file():
            #if there are weights find the one with the highest score on evaluations and set maxreward to that score so it doesn't get overwritten
            self.onlinenet.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
            maxrmean = load_checkpoint_score(checkpoint, Path(self.outputdir) / "runs", self.eval_max_steps)
            if maxrmean is None:
                print("Establishing best checkpoint score under the current evaluation time limit.")
                maxrmean = self.evaluate(0)
            save_checkpoint_score(checkpoint, maxrmean, self.eval_max_steps)
            print(f"Resuming from best checkpoint | Best evaluation score: {maxrmean:g}")
            #load target net as well
        self.targetnet.load_state_dict(self.onlinenet.state_dict())
        fire_action = self.enviroments.fire_action
        logger = TrainingLogger(self.rundir, self.step, fire_action, self.reward_print_interval)
        while self.step < self.trainingsteps:
            if self.step % 4 == 0:
                logger.start_collection()
                s, a, s2,r,terminated,truncated,game_reward = self.percieve()
                logger.record_batch(a, r, terminated, truncated, game_reward, step=self.step + 1)
                self.replay.newreplays(s, a, s2, r, terminated, truncated)
            if(self.step >= self.epsilondecaystart):
                self.stepgreedyepsilon()
                if self.step % 4 == 0:
                    logger.start_update()
                    #calculate model prediction
                    for i in range(2):
                        #calculate loss and grandients twice for two steps - because we sample two transitions per step (8 / 4)
                        self.optim.zero_grad()
                        y, q = self.getqupdate(self.replay.sampleminibatch(self.minibatchsize))
                        lossfunction = torch.nn.HuberLoss()
                        loss = lossfunction(y,q)
                        loss.backward()
                        #clip gradients for training stability to reduce enourmous reward deviation
                        torch.nn.utils.clip_grad_norm_(self.onlinenet.parameters(),max_norm=self.gradclippingmaxnorm)
                        self.optim.step()
                        logger.record_update(loss)
                if(self.step % 50000 == 0):
                    #evaluate model every 50000 steps and if it's better save it's weights as the new best.pt file
                    logger.start_evaluation()
                    meanr = self.evaluate(self.step/50000)
                    logger.end_evaluation()
                    if(meanr > maxrmean):
                        maxrmean = meanr
                        temporary = checkpoint.with_suffix(".pt.tmp")
                        torch.save(self.onlinenet.state_dict(), temporary)
                        temporary.replace(checkpoint)
                        save_checkpoint_score(checkpoint, maxrmean, self.eval_max_steps)
                    logger.refresh_graphs()

                if(self.step % self.targetsync == 0):
                    with torch.no_grad():
                        # make target network weights equal to online network weights
                        self.targetnet.load_state_dict(self.onlinenet.state_dict())
            self.step += 1
            logger.log_step(self.step, self.trainingsteps, self.epsilon)
        torch.save(self.onlinenet.state_dict(),f"{self.weigthdir}/onlinenetlast.pt")
        #torch.save(self.targetnet.parameters(),f"{self.weigthdir}/targetnetlast.pt")
    @property
    def eval_max_steps(self):
        # Include the initial frame in the two-minute video length.
        return self.eval_video_seconds * self.eval_video_fps - 1

    def evaluate(self, evalnum):
        #evaluate the model while also recording one episode
        evalenv = create_env(render_mode="rgb_array")
        videodir = Path(self.rundir) / "videos" / f"eval_{evalnum:g}"
        video = EvaluationVideo(videodir / "episode_01.mp4", fps=self.eval_video_fps)
        max_steps = self.eval_max_steps
        score = 0
        finished = False
        end_reason = "evaluation_time_limit"
        steps = 0
        try:
            state, _ = evalenv.reset()
            video.add(evalenv.render())
            for _ in range(max_steps):
                s = torch.tensor(state/255, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    a = self.onlinenet(s).argmax().item()
                state, r, terminated, truncated, _ = evalenv.step(a)
                score += r
                steps += 1
                video.add(evalenv.render())
                if terminated or truncated:
                    finished = True
                    end_reason = "game_over" if terminated else "environment_time_limit"
                    break
        finally:
            video.close()
            evalenv.close()
        log_evaluation(self.jsonlogsdir, evalnum, score, steps, finished, video.path,
                       max_steps=max_steps, end_reason=end_reason, training_step=self.step)
        return score

    
    def stepgreedyepsilon(self):
        #decay epsilon by % of steps
        if(self.step >= self.epsilondecaystart and self.step <= self.trainingsteps + self.epsilondecaystart):
            self.epsilon = max(0.0,self.epsilon - self.envcount/self.trainingsteps)
        
        

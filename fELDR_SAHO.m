function [gfs, gas, selacc] = fELDR_SAHO(problem, D, maxfe)
if contains(problem, 'cec17_func')
    fname = "cec17_func";
    sp = split(problem, "-");
    [Xmin, Xmax] = variable_domain(fname);
    problem_id = str2num(sp(2));
    fitness_fun = @(x) feval(fname, x', problem_id);
elseif contains(problem, 'cec15_func')
    sp = split(problem, "-");
    [Xmin, Xmax] = variable_domain("cec17_func");
    problem_id = str2num(sp(2));
    fitness_fun = @(x)(cec15problems('eval',x',problem_id));
elseif contains(problem, 'cec20_func')
    fname = "cec20_func";
    sp = split(problem, "-");
    [Xmin, Xmax] = variable_domain(fname);
    problem_id = str2num(sp(2));
    fitness_fun = @(x) feval(fname, x', problem_id);
elseif contains(problem, 'cec05_func')
    fname = "benchmark_func";
    sp = split(problem, "-");
    problem_id = str2num(sp(2));
    [Xmin, Xmax] = variable_domain(problem_id);
    %fitness_fun = @(x) feval('benchmark_func', x, problem_id);
    fitness_fun = benchmark_func_mod(problem_id, D);
else
    fname = 'FITNESS';
    [Xmin, Xmax] = variable_domain(problem);
    fitness_fun = @(x) feval(fname, x, problem);
end
%fname = 'benchmark_func';

warning('on');
debug = 0;




sn1 = 1;
gfs = zeros(1, fix(maxfe / sn1));
gas = zeros(1, fix(maxfe / sn1));
CE = zeros(maxfe, 2);

time_begin = tic;
%run

%---------------Initialization-----------------
%parameter setting
%population size
if D <= 30
    m = 5 * D;
else
    M = 100; m = M + fix(D / 10);
end

ps = m;

%initialization
%variable_domain;
%[Xmin, Xmax] = variable_domain(problem);

lu = [Xmin * ones(1, D); Xmax * ones(1, D)];
ub = Xmax * ones(1, D);
lb = Xmin * ones(1, D);
FES = 0; gen = 0;

Rmin = repmat(Xmin, 1, D);
Rmax = repmat(Xmax, 1, D);

VRmin = repmat(Rmin, ps, 1);
VRmax = repmat(Rmax, ps, 1);

XRRmin = repmat(lu(1, :), m, 1);
XRRmax = repmat(lu(2, :), m, 1);
p = XRRmin + (XRRmax - XRRmin) .* lhsdesign(m, D);%, 'Smooth', 'on');

fitness = zeros(1, m);

for ii = 1:m
    fitness(ii) = fitness_fun(p(ii,:));
    FES = FES + 1;
    
    if FES <= maxfe
        CE(FES, :) = [FES, fitness(ii)];
        
        if mod (FES, sn1) == 0
            cs1 = FES / sn1;
            gfs(1, cs1) = min(CE(1:FES, 2));
        end
        
    end
    
end

hx = p; hf = fitness;

[bestever, id] = min(fitness);

%%
pbest = p;
pbestval = fitness;
[gbestval, gbestid] = min(pbestval);
gbest = pbest(gbestid, :);

num_gen = 30; % 1(SSLPSO), 10, 20, 30?????申?申??申?申???申?申??申?申?Standard.GORS-SSLPSO?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申? 40, 50, 60, 80

%main loop

updatemodel = 1;
firstupdate = 1;

tlbocount = 0;
decount = 0;
tlbocountsuc = 0;
decountsuc = 0;

if (rand > 0.5)
    tlborun = 1;
else
    tlborun = 0;
end

centercount = 0;
subgen = 0;
count = 0; correct = 0;
repeat = 0;
sel_count = 0; sel_correct = 0;
while (FES < maxfe)
    %         %fprintf('Iteration: %d Fitness evaluation: %d Best fitness: %e\n', gen, FES, bestever);
    
    if mod(subgen, num_gen) == 0 && subgen > 1 %mod(gen, num_gen) == 0 % only meeting this condition, the top-ranking m data are used
        subgen = 0;
        updatemodel = 1;
        
        if (tlborun == 1)
            tlbocount = tlbocount + 1;
        else
            decount = decount + 1;
        end
        
        tlborunbefore = tlborun;
        
        %fprintf('Iteration: %d Fitness evaluation: %d Best fitness: %e\n', gen, FES, bestever);
        
        %[~,idx]=sort(fitness);
        idx = ELDRSurrogate.Argsort(p);
        p_app = p(idx, :); %f_app=fitness(idx);
        [~, ~, ip] = intersect(hx, p_app, 'rows');
        p_app(ip, :) = [];
        %f_app(ip)=[];
        if ~isempty(p_app) == 1
            sbest_pos = p_app(1, :);
            tpr = rand;
            tpc = fix(tpr * m);
            
            if tpc > size (p_app, 1)
                tpc = size (p_app, 1);
            end
            
            tpc = max(tpc, 2);
            
            if size (p_app, 1) == 1
                center = p_app(1, :);
            else
                center = mean(p_app(1:tpc, :), 1);
            end
            
            pred = ELDRSurrogate.Predict(center, sbest_pos);
            center_fit = fitness_fun(center);
            sbest_fit = fitness_fun(sbest_pos);
            if sign(pred) == sign(sbest_fit - center_fit)
                sel_correct = sel_correct + 1;
            end
            sel_count = sel_count + 1;
            
            if (pred > 0)
                sbest_pos = center;
                centercount = centercount + 1;
                %fprintf('centercount: %d \n', centercount );
            end
            
            sbesty = fitness_fun(sbest_pos); %feval(fname,sbest_pos);
            FES = FES + 1;
            CE(FES, :) = [FES, sbesty];
            
            if mod (FES, sn1) == 0
                cs1 = FES / sn1;
                gfs(1, cs1) = min(CE(1:FES, 2));
                gas(1, cs1) = correct / count;
                correct = 0;
                count = 0;
            end
            
            hx = [hx; sbest_pos]; hf = [hf, sbesty];
            [bestever, ib] = min([sbesty, bestever]);
            
            if ib == 1
                if (tlborun == 1)
                    tlbocountsuc = tlbocountsuc + 1;
                else
                    decountsuc = decountsuc + 1;
                end
                
            else
                
                if (tlborun == 1)
                    tlborun = 0;
                else
                    tlborun = 1;
                end
                
            end
            repeat = 0;
        else
            repeat = repeat + 1;
            fprintf("repeat=%d\n", repeat);
            if repeat >= 30
                fprintf("exit with repeat=%d\n", repeat);
            gfs(1, (1+FES):maxfe) = min(CE(1:FES, 2));
            gas(1, (1+FES):maxfe) = correct / count;
            selacc = sel_correct / sel_count;
            return;
            end
        end
        
        %fprintf('tlborun: %d tlbocount: %d tlbocountsuc: %d decount: %d decountsuc: %d \n', tlborunbefore,tlbocount ,tlbocountsuc,decount,decountsuc);
        
        % select the best m sample points to form the population
        [~, idx] = sort(hf); idx = idx(1:ps);
        p = hx(idx, :); fitness = hf(idx);
        
        %%
        pbest = p;
        pbestval = fitness;
        [~, gbestid] = min(pbestval);
        gbest = pbest(gbestid, :);
        
    end
    
    %%
    
    if (firstupdate == 1 || updatemodel == 1)
        updatemodel = 0;
        firstupdate = 1;
        %for i=1:10
        if (D > 30)
            NS = D; %ps; %2*(d+1);
        else
%             NS = 5 * D; %
            NS = D;
        end
        
        phdis = pdist2(p, hx);
        [~, sidx] = sort(phdis, 2);
%         while 1
        nidx = sidx; nidx(:, NS + 1:end) = [];
        nid = unique(nidx);
%         if length(nid)>=15
%             break;
%         end
%         NS = NS + 1;
%         end
        Xs = hx(nid, :);
        Fs = hf(nid);
        % ELDR surrogate
        eldr_lb = min(Xs, [], 1);
        eldr_ub = max(Xs, [], 1);
        eldr_lbp = min(p, [], 1);
        eldr_ubp = max(p, [], 1);
        eldr_lb = min(eldr_lb, eldr_lbp);
        eldr_ub = max(eldr_ub, eldr_ubp);
        % Train ELDR surrogates
        randidx = randperm(length(Fs));
        train_num = fix(length(Fs) * 0.8);
        trainx = Xs(randidx(1:train_num), :);
        trainf = Fs(randidx(1:train_num));
        testx = Xs(randidx((train_num+1):end),:);
        testf = Fs(randidx((train_num+1):end));
        real_rank = tiedrank(testf);
        [~, real_idx] = sort(testf);
%         logrank=log2(1:length(real_idx));
%         logrank(1)=1;
        %real_rank = tiedrank(Fs);
%         ELDR_SIG = ELDR4("sigmoid", D, 10 * D + 1, 2^0, lb, ub);
%         [ELDR_SIG, train_acc_SIG, ~] = ELDR_SIG.Train(trainx, trainf', 0.0);
%         pred_idx = ELDR_SIG.Argsort(testx);
%         %pred_idx = ELDR_MQ.Argsort(Xs);
%         pred_rank = 1:length(pred_idx);
%         pred_rank(pred_idx) = pred_rank;
%         acc_SIG = corr(real_rank', pred_rank', 'Type', 'Kendall');
%         pred_score=length(pred_rank)+1-pred_rank;
%         DCG_SIG=sum(pred_score./logrank(real_idx));
%         pred_of_top_rank_SIG = pred_rank(real_idx(1));
%         acc_SIG = -inf;
        ELDR_MQ = fELDR("multiquadric", D, 2 * D + 1, 2^-5, eldr_lb, eldr_ub);
        [ELDR_MQ, train_acc_MQ, ~] = ELDR_MQ.Train(trainx, trainf', 0.0);
        ELDRSurrogate = ELDR_MQ;
        pred_idx = ELDR_MQ.Argsort(testx);
        %pred_idx = ELDR_MQ.Argsort(Xs);
        pred_rank = 1:length(pred_idx);
        pred_rank(pred_idx) = pred_rank;
        acc_MQ = corr(real_rank', pred_rank', 'Type', 'Kendall');
%         [ELDR_MQ, acc_MQ] = ELDR_MQ.TrainMultiC(trainx, trainf', -5:5:5, 0.0);
        %ELDR_GAU = ELDR("gaussian", D, length(trainf), 2^-3, eldr_lb, eldr_ub);
        ELDR_GAU = fELDR("gaussian", D, 10 * D + 1, 2^-3, eldr_lb, eldr_ub);
        [ELDR_GAU, train_acc_GAU, ~] = ELDR_GAU.Train(trainx, trainf', 0.0);
        pred_idx = ELDR_GAU.Argsort(testx);
        %pred_idx = ELDR_GAU.Argsort(Xs);
        pred_rank = 1:length(pred_idx);
        pred_rank(pred_idx) = pred_rank;
        acc_GAU = corr(real_rank', pred_rank', 'Type', 'Kendall');
%         votes = zeros(1, 3);
        [~, max_i] = max([acc_GAU, acc_MQ]);
        switch(max_i)
%             case 1
%                 ELDRSurrogate = ELDR_SIG;
            case 1
                ELDRSurrogate = ELDR_GAU;
                
            case 2
                ELDRSurrogate = ELDR_MQ;
                
        end
%         acc_GAU = -inf;
        %[ELDR_GAU, acc_GAU] = ELDR_GAU.TrainMultiC(trainx, trainf', -5:5, 0.0);
        % model selection
%         if acc_MQ < acc_GAU
%             if acc_GAU > acc_SIG
%             ELDRSurrogate = ELDR_GAU;
%             else
%                 ELDRSurrogate = ELDR_SIG;
%             end
%         else
%             if acc_MQ > acc_SIG
%             ELDRSurrogate = ELDR_MQ;
%             else
%                 ELDRSurrogate = ELDR_SIG;
%             end
%         end
        %[ELDRSurrogate, TrainAcc, ~] = ELDRSurrogate.Train(Xs, Fs', 0.0);
    end
    
    %%
    %   fitness=FUN(p);     fitness=fitness';
    fitness = ELDRSurrogate.CalcScore(p);
    
    %% ********************* Phase 2 ************************ behavioral learning
    if tlborun == 1
        gen = gen + 2;
        subgen = subgen + 2;
        
        if subgen > num_gen
            subgen = num_gen;
        end
        
        Partner = randperm(m);
        % There is a remote possibility that the ith student will have itself as its partner
        % No experiment is available in literature on the disadvantages of
        % a solution having itself as partner solution.
        
        for i = 1:m
            
            % ----------------Begining of the Teacher Phase for ith student-------------- %
            mean_stud = mean(p);
            
            % Determination of teacher
            [~, ind] = min(fitness);
            %ind = ELDRSurrogate.Argmin(p);
            best_stud = p(ind, :);
            
            % Determination of the teaching factor
            TF = randi([1 2], 1, 1);
            
            % Generation of a new solution
            NewSol = p(i, :) + rand(1, D) .* (best_stud - TF * mean_stud);
            
            % Bounding of the solution
            NewSol = max(min(ub, NewSol), lb);
            
            % Evaluation of objective function
            %NewSolObj = FITNESSFCN(NewSol);
            %NewSolObj = FUN(NewSol);
            NewSolObj = ELDRSurrogate.CalcScore(NewSol);
            
            % Greedy selection
            %%% TEST
            TmpNewSolObj =  fitness_fun(NewSol);
            TmpOldSolObj =  fitness_fun(p(i,:));
            %pred = ELDRSurrogate.Predict(NewSol, p(i, :));
            pred = fitness(i) - NewSolObj;
            if sign(pred) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
            %%% TEST
            if (pred > 0)
                %if (NewSolObj < fitness(i))
                p(i, :) = NewSol;
                fitness(i) = NewSolObj;
            end
            
            % ----------------Ending of the Teacher Phase for ith student-------------- %
            
            % ----------------Begining of the Learner Phase for ith student-------------- %
            % Generation of a new solution
%             if (ELDRSurrogate.Predict(p(i, :), p(Partner(i), :)) > 0)
            if (fitness(i)< fitness(Partner(i)))
                NewSol = p(i, :) + rand(1, D) .* (p(i, :) - p(Partner(i), :));
            else
                NewSol = p(i, :) + rand(1, D) .* (p(Partner(i), :) - p(i, :));
            end
            
            % Bounding of the solution
            NewSol = max(min(ub, NewSol), lb);
            
            % Evaluation of objective function
            %NewSolObj =  FUN(NewSol);
            NewSolObj = ELDRSurrogate.CalcScore(NewSol);
            
            % Greedy selection
            %pred = ELDRSurrogate.Predict(NewSol, p(i, :));
            pred = fitness(i) - NewSolObj;
            %%% TEST
            TmpNewSolObj =  fitness_fun(NewSol);
            TmpOldSolObj =  fitness_fun(p(i,:));
            if sign(pred) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
            %%% TEST
            if (pred > 0)
                %if(NewSolObj< fitness(i))
                p(i, :) = NewSol;
                fitness(i) = NewSolObj;
            end
            
            % ----------------Ending of the Learner Phase for ith student-------------- %
            
        end
        
    else
        gen = gen + 1;
        subgen = subgen + 1;
        %% Generating evolution matrix M.
        F = 0.5;
        Cr = 0.9;
        %% crossover rate.
        %  The canonical DE form:
        %  VBmat(ps*D) decides the vibration style. For the formal DE,
        %  VBmat = labmat | onemat
        %  Implemention of onemat:
        %  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        onemat = zeros(ps, D);
        
        for j = 1:ps
            indexJ = ceil(rand() * D);
            onemat(j, indexJ) = 1;
        end
        
        %  %Implemention of labmat:
        CRmat = repmat(Cr, ps, D);
        Randmat = rand(ps, D);
        labmat = Randmat <= CRmat;
        %  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        label = labmat | onemat;
        pos_u = [];
        
        for j = 1:ps
            
            % ?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申僉?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申?????申?申??申?申???申?申??申?申????申?申??申?申???申?申??申?申蛤
            index = randperm(ps);
            r1 = index(1);
            r2 = index(2);
            r3 = index(3);
            
            if j == r1
                r1 = index(4);
            elseif j == r2
                r2 = index(4);
            elseif j == r3
                r3 = index(4);
            end
            
            %  newpop = pop(r1,:) + F*(pop(r2,:) - pop(r3,:));
            pos_u(j, :) = gbest + F * (p(r2, :) - p(r3, :));
            
        end
        
        p = pos_u;
        
        p(~label) = pbest(~label);
        %
        p = ((p >= VRmin) & (p <= VRmax)) .* p ...
            + (p < VRmin) .* (VRmin + pbest) / 2 + ...
            + (p > VRmax) .* (VRmax + pbest) / 2;
        % p=((p>=VRmin)&(p<=VRmax)).*p...
        %  +(p<VRmin).*(VRmin+0.25.*(VRmax-VRmin).*rand(ps,D))+(p>VRmax).*(VRmax-0.25.*(VRmax-VRmin).*rand(ps,D));
        
        % gen = gen + 1;
        
        %%
        pbestval = fitness;
        %fitness=FUN(p);     fitness=fitness';
        fitness = ELDRSurrogate.CalcScore(p); %fitness = fitness';
        %preds = ELDRSurrogate.Predict(p, pbest);
        preds = pbestval - fitness;
        %%% TEST
        for i = 1:ps
            pred = preds(i);
            TmpNewSolObj =  fitness_fun(p(i,:));
            TmpOldSolObj =  fitness_fun(pbest(i,:));
            if sign(pred) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
        end
        %%% TEST
        
        %bin = (pbestval > fitness)';
        bin = (preds > 0)';
        
        pbest(bin == 1, :) = p(bin == 1, :);
        pbestval(bin==1) = fitness(bin==1);
        
        [gbestval,gbestid] = min(pbestval);
        %gbestid = ELDRSurrogate.Argmin(pbest);
        gbest = pbest(gbestid, :);
        p = pbest;
    end
%     fprintf('Iteration: %d Fitness evaluation: %d Best fitness: %e C: %f Act: %s Acc: %f\n', gen, FES, bestever, ELDRSurrogate.C, ELDRSurrogate.Act, correct / count);

end
selacc = sel_correct / sel_count;
end

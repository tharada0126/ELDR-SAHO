function [gfs, gas, selacc] = SAHO(problem, D, maxfe)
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
    %fitness_fun = @(x) benchmark_func_(x, problem_id);
    fitness_fun = benchmark_func_mod(problem_id, D);
else
    fname = 'FITNESS';
    [Xmin, Xmax] = variable_domain(problem);
    fitness_fun = @(x) feval(fname, x, problem);
end
%fname = 'FITNESS';

warning('off');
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
p = zeros(m, D);
v = zeros(m, D);
%variable_domain;
%[Xmin, Xmax] = variable_domain(problem);
lu = [Xmin * ones(1, D); Xmax * ones(1, D)];
lu = [Xmin * ones(1, D); Xmax * ones(1, D)];
ub = Xmax * ones(1, D);
lb = Xmin * ones(1, D);
FES = 0; gen = 0;
%     rand('seed', sum(100 * clock));

Rmin = repmat(Xmin, 1, D);
Rmax = repmat(Xmax, 1, D);

% VRmin(ps*D) ???��?��??��?��???��?��??��?��С???��?��??��?��߽???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��
VRmin = repmat(Rmin, ps, 1);
VRmax = repmat(Rmax, ps, 1);

XRRmin = repmat(lu(1, :), m, 1);
XRRmax = repmat(lu(2, :), m, 1);
p = XRRmin + (XRRmax - XRRmin) .* lhsdesign(m, D);

fitness = zeros(1, m);

for ii = 1:m
    fitness(ii) = fitness_fun(p(ii, :)); %feval(fname,p(ii,:));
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
gbpos = p(id, :);

%%
pbest = p;
pbestval = fitness;
[gbestval, gbestid] = min(pbestval);
gbest = pbest(gbestid, :);
gbestrep = repmat(gbest, ps, 1);

num_gen = 30; % 1(SSLPSO), 10, 20, 30???��?��?Standard.GORS-SSLPSO???��?��??��?��? 40, 50, 60, 80

gbestval_old = gbestval;
%main loop

updatemodel = 1;
firstupdate = 1;

tlbocount = 0;
decount = 0;
tlbocountsuc = 0;
decountsuc = 0;

%             tlborun=0;

if (rand > 0.5)
    tlborun = 1;
else
    tlborun = 0;
end

%             tlborun =0;
%             quatrerun =0;
noupdate = 0;

centercount = 0;
%tpr =0.05;
%main loop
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
        
        [~, idx] = sort(fitness);
        p_app = p(idx, :); f_app = fitness(idx);
        [~, ~, ip] = intersect(hx, p_app, 'rows');
        p_app(ip, :) = [];
        f_app(ip) = [];
        
        if ~isempty(p_app) == 1
            sbest_pos = p_app(1, :);
            %???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��ƽ???��?��??��?��???��?��??��?��ֵ begin
            tpr = rand;
            tpc = fix(tpr * m);
            
            if tpc > size (p_app, 1)
                tpc = size (p_app, 1);
            end
            
            tpc = max(tpc, 2);
            
            if size (p_app, 1) == 1 %ֻʣһ???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��ʱ
                center = p_app(1, :);
            else
                center = mean(p_app(1:tpc, :), 1);
            end
            
            %???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��ƽ???��?��??��?��???��?��??��?��ֵ end
            
            centerfitness = FUN(center);
            center_fit = fitness_fun(center);
            sbest_fit = fitness_fun(sbest_pos);
            if sign(f_app(1) - centerfitness) == sign(sbest_fit - center_fit)
                sel_correct = sel_correct + 1;
            end
            sel_count = sel_count + 1;
                       
            if (centerfitness < f_app(1)) %ƽ???��?��??��?��???��?��??��?��ֵ???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��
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
            
            if ib == 1 %ȡ???��?��??��?��ø???��?��??��?��???��?��??��?��õĽ???��?��??��?��
                gbpos = sbest_pos;
                
                if (tlborun == 1)
                    tlbocountsuc = tlbocountsuc + 1;
                else
                    decountsuc = decountsuc + 1;
                end
                
            else %û???��?��??��?��???��?��??��?��ȡ???��?��??��?��ø???��?��??��?��???��?��??��?��õĽ⣬???��?��??��?��л???��?��??��?��
                
                if (tlborun == 1)
                    tlborun = 0;
                else
                    tlborun = 1;
                end
                
            end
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
        [gbestval, gbestid] = min(pbestval);
        gbest = pbest(gbestid, :);
        gbestrep = repmat(gbest, ps, 1);
        
        %                     p;    fitness;
    end
    
    %%
    
    if (firstupdate == 1 || updatemodel == 1)
        updatemodel = 0;
        firstupdate = 1;
        
        %% ********************* RBF modeling ************************
        %{
        if (d>30)
                % Local model for 50D / 100D
                NS=2*(d+1);
                phdis=real(sqrt(p.^2*ones(size(hx'))+ones(size(p))*(hx').^2-2*p*(hx')));
                [~,sidx]=sort(phdis,2);
                nidx=sidx; nidx(:,NS+1:end)=[];
                nid=unique(nidx);
                trainx=hx(nid,:);
                trainf=hf(nid);
            else
                % Global model for 10D / 20D / 30D
                trainx=hx;  trainf=hf;
        end
        %}
        if (D > 30)
            NS = D; %ps; %2*(d+1);
        else
            NS = 5 * D; %
        end
        
        phdis = real(sqrt(p.^2 * ones(size(hx')) + ones(size(p)) * (hx').^2 - 2 * p * (hx')));
        [~, sidx] = sort(phdis, 2);
        nidx = sidx; nidx(:, NS + 1:end) = [];
        nid = unique(nidx);
        trainx = hx(nid, :);
        trainf = hf(nid);
        % radial basis function interpolation----(RBF-interpolation)
        flag = 'cubic';
        [lambda, gamma] = RBF(trainx, trainf', flag);
        FUN = @(x) RBF_eval(x, trainx, lambda, gamma, flag);
    end
    
    %%
    %   fitness=FUN(p);     fitness=fitness';
    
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
            best_stud = p(ind, :);
            
            % Determination of the teaching factor
            TF = randi([1 2], 1, 1);
            
            % Generation of a new solution
            NewSol = p(i, :) + rand(1, D) .* (best_stud - TF * mean_stud);
            
            % Bounding of the solution
            NewSol = max(min(ub, NewSol), lb);
            
            % Evaluation of objective function
            %NewSolObj = FITNESSFCN(NewSol);
            NewSolObj = FUN(NewSol);
            
            % Greedy selection
            %%% TEST
            TmpNewSolObj =  fitness_fun(NewSol);
            TmpOldSolObj =  fitness_fun(p(i,:));
            if sign(fitness(i) - NewSolObj) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
            %%% TEST
            if (NewSolObj < fitness(i))
                p(i, :) = NewSol;
                fitness(i) = NewSolObj;
            end
            
            % ----------------Ending of the Teacher Phase for ith student-------------- %
            
            % ----------------Begining of the Learner Phase for ith student-------------- %
            % Generation of a new solution
            if (fitness(i) < fitness(Partner(i)))
                NewSol = p(i, :) + rand(1, D) .* (p(i, :) - p(Partner(i), :));
            else
                NewSol = p(i, :) + rand(1, D) .* (p(Partner(i), :) - p(i, :));
            end
            
            % Bounding of the solution
            NewSol = max(min(ub, NewSol), lb);
            
            % Evaluation of objective function
            NewSolObj = FUN(NewSol);
            
            % Greedy selection
            %%% TEST
            TmpNewSolObj =  fitness_fun(NewSol);
            TmpOldSolObj =  fitness_fun(p(i,:));
            if sign(fitness(i) - NewSolObj) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
            if (NewSolObj < fitness(i))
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
            
            % ???��?��??��?��???��?��??��?��???��?��??��?��ѡ???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��???��?��??��?��Ⱥ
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
        fitness = FUN(p); fitness = fitness';
        %%% TEST
        for i = 1:ps
            pred = pbestval(i) - fitness(i);
            TmpNewSolObj =  fitness_fun(p(i,:));
            TmpOldSolObj =  fitness_fun(pbest(i,:));
            if sign(pred) == sign(TmpOldSolObj - TmpNewSolObj)
                correct = correct + 1;
            end
            count = count + 1;
        end
        %%% TEST
        
        bin = (pbestval > fitness)';
        
        pbest(bin == 1, :) = p(bin == 1, :);
        pbestval(bin == 1) = fitness(bin == 1);
        
        [gbestval, gbestid] = min(pbestval);
        gbest = pbest(gbestid, :);
        gbestrep = repmat(gbest, ps, 1);
        p = pbest;
    end
        %fprintf('Iteration: %d Fitness evaluation: %d Best fitness: %e Acc: %f\n', gen, FES, bestever, correct / count);
end
    selacc = sel_correct / sel_count;
end


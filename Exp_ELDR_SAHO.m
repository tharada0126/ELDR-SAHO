
clear,clc
rng('default');
rng('shuffle');
warning('off');
%d=100;%dimension of problem
%Ds = [10, 20, 30, 50, 100];
%Ds = [10, 20, 30];
%Ds = [10, 30, 50, 100];
Ds = [100];
problems1 = ["Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"];
%Ds = [10, 30, 50, 100];
problem_ids = [10, 16, 19];
problems = [problems1, repmat("cec05_func-", 1, length(problem_ids)) + string(problem_ids)];

%Ds = [100];
%problems = ["Ellipsoid"];
for d = Ds
    if d <= 30
        maxfe=11*d;
    else
        maxfe=1000;
    end
    runnum=20;
    
    if d ~= 20
    [problem_mesh, run_mesh] = meshgrid(problems, 1:runnum);
    num_pairs = length(problems) * runnum;
    else
        [problem_mesh, run_mesh] = meshgrid(problems1, 1:runnum);
        num_pairs = length(problems1) * runnum;
    end
    
%     for L = 8:10
%         for C = [-5,0,5]
%             for act = ["gaussian"]
    parfor pair_id=1:num_pairs
        problem = problem_mesh(pair_id);
        run = run_mesh(pair_id);
        L = 20;
        C = 0;
        act = "sel";
        output_fname = sprintf("../results/ELDR_SAHO/ELDR_SAHO.v9_%s_%dD_%d.csv", problem, d, run);
        %output_fname = sprintf("../results/ELDR_SAHO_%s_%dD_%d.csv", problem, d, run);
        %run
        disp(output_fname);
        if exist(output_fname, 'file') == 0
            
            [gfs, gas] = ELDR_SAHO(problem, d, maxfe);
            %[gfs, ~] = ELDR_SAHO(problem, d, maxfe, 4*d+1, 2^5, "multiquadric");
            %gsamp1(run,:)=gfs;
            writematrix([(1:maxfe)', gfs', gas'], output_fname);
        end
    end
%             end
%         end
%     end
end
disp("finish");
%
% best_samp=min(gsamp1(:,end));
% worst_samp=max(gsamp1(:,end));
% samp_mean=mean(gsamp1(:,end));
% samp_median=median(gsamp1(:,end));
% std_samp=std(gsamp1(:,end));
% out1=[best_samp,worst_samp,samp_median,samp_mean,std_samp];
% out1
% gsamp1_ave=mean(gsamp1,1);
% gsamp1_log=log(gsamp1_ave);
%
% for j=1:maxfe
%     if mod(j,sn1)==0
%         j1=j/sn1; gener_samp1(j1)=j;
%     end
% end
%
% figure(1);
% plot(gener_samp1,gsamp1_log,'.-k','Markersize',16)
% legend('ELDR-SAHO');
% xlim([m,maxfe]);
% xlabel('Function Evaluation Calls ');
% ylabel('Mean Fitenss Value (Natural log)');
% % % % title('2005 CEC Benchmark Function (F10)')
% % % % title('Ackley Function')
% % % % title('Griewank Function')
% % % % title('Rastrigin Function')
% % % % title('Rosenbrock Function')
% % % % title('Ellipsoid Function')
% time_cost=toc(time_begin);

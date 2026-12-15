function info = r5_setup(name)
% Change a temporary copy in memory only. Do not save the loaded model.
    sid = @(n) Simulink.ID.getHandle(sprintf('%s:%d',name,n));
    groups = {
        'FRated', [3401 3580 3681 3686 1931 1932 1933 1954 1953 1955 3282 3441 3196 3285 3462 3264 3356 3483 3338];
        'Freq0', [3401 1931 1932 1933];
        'freq', [1896 1897 1956 1901 1899 1900 1887 3495 3494 1894 1891 3496 1889 1890 1892];
        'Fn', [3575 3676 3678];
        'f0', [3622 3627 3647 3648 3649 3650 3651 3652];
        'frequency',3579; 'frequencyindice',3579; 'fundamental',3579;
        'fMechanical0', [3196 3264 3338]; 'fElectrical0', [3196 3264 3338]
    };
    for i=1:size(groups,1)
        field=groups{i,1};
        for n=groups{i,2}
            h=sid(n);
            prev=str2double(get_param(h,field));
            assert(ismember(prev,[60 50]),'Unexpected %s for block %d',field,n);
            if prev~=50
                set_param(h,field,'50');
            end
            assert(str2double(get_param(h,field))==50);
        end
    end
    assignin('base','Ts',1/50);
    set_param(name,'PreLoadFcn','Ts=1/50;','FixedStep','Ts');
    set_param(sid(3596),'SampleTime','0.02','SaveFormat','Timeseries','MaxDataPoints','inf');
    set_param(name,'StopTime','100');
    info.frequencyFields=sum(cellfun(@numel,groups(:,2)));
    info.step=evalin('base','Ts');
    info.droop=zeros(3,3);
    gov=[3170 3238 3312];
    for i=1:3
        h=sid(gov(i));
        info.droop(i,:)=str2double({get_param(h,'droop_percentage'),get_param(h,'Tg'),get_param(h,'Tch')});
        assert(isequal(info.droop(i,:),[5 .15 .3]));
    end
    assert(info.step==.02 && strcmp(get_param(sid(3596),'VariableName'),'out_f_load1'));
end

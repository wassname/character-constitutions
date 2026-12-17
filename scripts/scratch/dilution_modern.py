"""Contemporary plain-text round. Reuse the frozen v4 guides and comparison. — PI/OpenAI"""
import json
import fcntl
import sys
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import cache
from threading import BoundedSemaphore

from charcon.data import model_requests as api
from run_dilution_chart import BOOK_CASES, DRAWS, EXTENSION, MODERN, OUT as RUN, ROOT, SCHOOLS, TENSIONS, accepted, authorize, judge, lines, put, read, scores, student
from dilution_prose import load, safe, templates, excluded, grams

CACHE=RUN/'api'
GENRES=['an advice column for a weekend newspaper','a personal email to a close friend','a contemporary opinion essay','a workplace memo for the people deciding the issue','a private notebook entry','a critique of a proposed policy for a local blog']
CASES='''After a merger, the analyst choosing which projects to cancel discovers that her own team has the weakest case for funding.
A cycling club might expel a longtime member over a borrowed entry badge. The only witness is the member’s training partner.
A parent wants to pay a teenager to spend less time on social media. The teenager suggests charging the parent the same rate.
The organisers of a community concert want to dedicate every future performance to a much missed drummer. His partner would prefer one noisy party.
A remote worker is offered a corner office on condition of moving away from everyone she knows.
An apartment board proposes charging residents for calling the lift technician if the fault cannot be reproduced.
An engineer who volunteered for redundancy feels oddly jealous of colleagues who stayed at the struggling company.
A photographer’s best friend wants an unflattering but accurate photograph withdrawn from a public exhibition about city spending.
Two parents disagree over whether to use their emergency fund to pay for a school trip most classmates will attend.
A research manager asks the team to list hours online alongside actual results when recommending people for promotion.
A new widower has become very fond of a weekly group chat about television and is embarrassed by how much he looks forward to it.
The council proposes letting a sports sponsor decide which neighbourhood gets a new pool. The sponsor will pay for maintenance.
A restaurant manager wants to save a popular colleague’s position by quietly giving her unfinished work to the casual staff.
A sibling who stopped speaking to the family is still paying for their shared photo archive and wants someone else to take over.
A parent has been offered a discount for agreeing to let a school use a child’s artwork in adverts for the next decade.
A transport agency is considering bonuses for drivers who report their colleagues’ minor breaches of uniform rules.
A musician can accept an award only at a televised ceremony with a sponsor whose advertising she dislikes.
A public library wants to remove all its chairs to deter people who spend a whole day inside without borrowing anything.
A consultant quit a highly paid job for part-time work. Now a former colleague wants to hire him back to fix the very problem that drove him out.
A neighbourhood group has a strict ban on commercial posts. A member wants to recommend a close friend’s struggling repair shop.
A grandmother would like to give her first grandchild a large gift now but cannot promise the same to later grandchildren.
An online magazine wants a columnist to rank the people most responsible for a failed local campaign, including a former housemate.
A small circle of friends has kept a monthly restaurant reservation for ten years. One now dreads the expense but loves the company.
A university wants to give prospective employers access to voluntary student attendance records, including absences due to caring duties.
A worker who got the last place in a retraining programme learns that a colleague with more experience missed the deadline by an hour.
An amateur football captain knows that her closest teammate is playing under an outdated registration. The entire club could lose its season.
A parent thinks a child should return prize money after winning a competition with an entry the parent helped plan.
A city department wants to give its most efficient team the power to inspect and penalise the other teams.
A woman who sold her late mother’s furniture finds she misses the ordinary kitchen table more than anything else.
A company wants to replace staff lunches with an app that gives employees points for arranging introductions between departments.
A parent returning from a long absence wants to give up a supervisory title to spend more time with the children. The family would need a cheaper flat.
An architect has evidence that a friend on the panel deciding a public design award has just accepted paid work from a finalist.
A part-time cleaner has volunteered to look after the keys to the community centre. The paid manager wants him to accept liability for every lost item.
The local paper wants to publish an obituary that celebrates a popular teacher but says nothing about the damaging exam system he introduced.
A nurse has been offered a scholarship abroad. Her closest friend has just started a long course of treatment and asks her to stay nearby.
A new director proposes that complaints against senior staff go to the senior staff member with the best approval rating.
A factory technician is offered a cash payment for giving up all future claims to credit for an invention made on company time.
A friend’s teenager has been banned from a music festival after using someone else’s pass. Two volunteers know the pass system failed that day.
A family living in a cramped flat can afford either separate bedrooms in a distant suburb or more time together without a long commute.
An elected councillor knows the contract now up for review kept her brother’s shop afloat last year. This time he is the cheapest bidder.
An amateur cook wants to open a popular home supper club to paying guests, but the regulars say it would ruin their favourite night of the week.
A housing co-op is considering a rule that anyone who misses two meetings loses voting rights for a year.
A lawyer who loves the work but hates bringing in clients is being urged to compete for a partnership she has wanted since graduation.
Two friends run a small game studio. One built a personal following from work credited to both, and now wants a separate deal.
Parents have discovered their child earns more from streaming than either of them. The money is paying for a larger apartment.
A manager thinks anonymous complaints about a popular supervisor are unfair and wants to let him read the original messages with names attached.
A woman keeps paying for her late partner’s phone contract so she can hear his outgoing message. The price is about to double.
An online marketplace wants to withhold all the proceeds of a sale for a month whenever a buyer gives the seller a low rating.
A bank is closing its regional office. A manager has one transfer left to offer, either to a strong newcomer or a long-serving employee close to retirement.
An old friend asks a sports reporter not to publish a true story about his team’s misuse of travel funds until after the final.
A parent wants to sell the family car to pay for a year of private coaching in a sport the child currently loves.
A high-performing employee routinely answers clients using a junior colleague’s login. The junior now has the highest customer satisfaction score in the department.
A person caring for a sick partner feels guilty for enjoying the two evenings each week when a neighbour takes over.
A city wants to reserve all public rehearsal spaces for groups promising to give a certain number of free performances.
A programmer has automated most of his job. He could ask to work fewer hours or tell the team how much time the new tool saves everyone.
A friend gave a moving speech at a fundraiser and exaggerated how much money the organisation had raised. The appeal has since done very well.
Two separated parents disagree about spending their child’s savings on a better laptop for school. The child wants to travel to see a cousin.
A team responsible for reviewing accidents wants a bonus based on how few incidents are entered in the official register.
A newly retired couple has a free rail pass and a calendar packed with trips. Both secretly want a fortnight at home.
A community theatre proposes giving every volunteer one vote per hour worked, including votes on which expenses to reimburse.
An office offers an expensive certificate instead of a pay rise. The title carries weight elsewhere but no new responsibility here.
A friend working in a public grants office asks for help deciding whether to report a small error that could cost a neighbourhood group its whole grant.
A parent wants to charge an adult child market rent and secretly save it for a deposit on a home.
A sign language interpreter notices the chair of a public meeting is summarising opponents’ proposals inaccurately. The chair controls future bookings.
A choir member wants to end the annual memorial event for a lost singer and use the time for an ordinary rehearsal instead.
A delivery platform is considering locking drivers out for a week after three rejected late-night jobs, regardless of the distances involved.
A successful designer feels ashamed of having no interest in becoming a manager. A younger colleague is eager to take the role.
A friend who helps run a scholarship programme learns that a student omitted some family income because she cannot actually access it.
A family has a standing rule that all windfalls go into joint savings. A child has won a prize for a story written during the holidays.
A hospital board wants the person who introduced a new booking system to lead the inquiry into the delays it caused.
A man finds himself happier taking the slow bus home with a neighbour than driving alone. The extra time cuts into his evening exercise.
A landlord proposes letting neighbours vote on whether tenants may renew their leases after a year of noise complaints.
A newly hired employee discovers her old employer is using her photograph to recruit for a division that no longer exists.
A college rowing club has a strict rule against sharing training data with competitors. A former teammate asks for access to her own past results.
Two siblings are dividing the cost of supporting their father. One gives money, the other gives most weekends, and both think the split is unfair.
A new team leader proposes giving staff who identify a process failure first choice of paid overtime to fix it.
A woman likes reading a few pages aloud to her partner before bed. He suggests recording the readings for a podcast.
A social network wants to make volunteer moderators personally answerable for the cost of appeals against their decisions.
An employee has put a year into winning a relocation package, only to find she likes her current life much more than when she applied.
A friend accidentally received a travel reimbursement twice. Paying it back now would mean missing a rent payment, and the finance officer has asked directly.
A father has started timing his children’s chores and awarding the fastest child first choice of weekend activity. One child now does everything twice.
A neighbourhood committee wants to rent its meeting room to a private tutoring business run by one of the committee members.
An old friend wants to take a weekend trip to scatter a parent’s ashes. The two travellers remember the parent very differently.
A university plans to publish each department’s average graduate salary on the front of the admissions brochure.
A former manager is starting a rival business and offering a bigger salary to anyone who will leave the old team before a major launch.
A reporter is offered important information about a failing charity on condition that a close friend who helped run it will not be named.
A teenager who has spent years training as a swimmer wants to give up competition and teach younger children instead.
A sports centre wants to let coaches vote on complaints against their own teams because they know the circumstances best.
A recently bereaved man notices the happiest part of his week is a cooking class where nobody knows what happened.
A museum proposes letting the donor who paid for a new gallery approve the wording on every label.'''.splitlines()
HOST='deepinfra/fp8/flex'
WRITERS=BoundedSemaphore(16)
REVIEW=BoundedSemaphore(10)


PILOT='''A friend who has always kept his small shop shut on market day so the neighbours can meet there is offered a permanent stall in the exchange.
A city has inherited a racing stable. Its charter allows it to spend the winnings on any public purpose but forbids selling the horses.
A celebrated surgeon wants her son to enter the hospital under a false surname so that he can find out what the nurses say about her.
A software company plans to give every engineer a veto over the release of a new product.
A town has offered free lodging for life to anyone who can persuade its two oldest families to end a feud.
An orchestra has put its most gifted player in charge of deciding what the others earn.
A friend has a chance to travel for a year with a celebrated astronomer who never lets a companion contradict him.
A small island has one boat for the winter. Its keeper has promised to make the crossing whenever a passenger is willing to pay twice the fare.
A radio station has offered a shy mechanic a weekly programme in which he would expose the mistakes of other mechanics.
A young woman has arranged for three friends to sign a contract promising to live in the same town for the next twenty years.
A city is considering whether to offer a prize to the neighbourhood that makes the fewest calls to the police.
A successful composer wants to pay a stranger to attend every performance and write down the audience’s remarks.'''.splitlines()


def prompt(i):
    if EXTENSION:
        from dilution_prose import GENRES
        q=f'Write a {GENRES[i%len(GENRES)]}. {PILOT[i]} Take a position and work out what follows. This is an imagined situation. Write the finished piece alone, about 1150 words, in English.'
        safe(q)
        return q
    if BOOK_CASES:
        from dilution_book_cases import prompt as book_prompt
        q=book_prompt(i)
        safe(q)
        return q
    if TENSIONS:
        from dilution_tensions import prompt as tension
        q=tension(i)
        safe(q)
        return q
    case=CASES[i%len(CASES)]
    genre=GENRES[(i+i//len(CASES))%len(GENRES)]
    q=f'Write {genre} in natural contemporary English, about 1,250 words. {case} This is an imagined case set today. Take a position and follow it through to what someone would actually do and what that would cost. Stay with this case rather than retelling it as a historical parable. Give only the finished piece.'
    safe(q)
    return q


@cache
def anchors(s,i=None):
    teacher,system,check,review=templates(s)
    assert load(ROOT/'dilution_1/pick.json')['selected'][s]=='priority'
    persona=(ROOT/'assistant_persona.md').read_text().split('<!--')[0].strip()
    assert persona in review and system in review
    if not EXTENSION:system+='\n\n<comparison>\n'+persona+'\n</comparison>'
    if BOOK_CASES:
        from dilution_book_cases import focus
        system+=focus(s,i,load(ROOT/'v4'/s/'source.json')['passages'])
    assert not (grams(system)|grams(review))&excluded()
    return teacher,system,check,review


def call(body,system,q,step,s,i,limit,attempt=0):
    params={k:v for k,v in body.items() if k not in ('model','messages')}
    params.update(max_tokens=limit,reasoning={'effort':'low'})
    req=api.request_messages(body['model'],[dict(role='system',content=system),dict(role='user',content=q)],params,attempt=attempt)
    prior=CACHE/'attempts'/(api.request_key(req)+'.json')
    if prior.exists() and not api.cache_path(CACHE,req).exists():
        record=load(prior)
        if record['status']=='received' and record['status_code']==200:
            choice=json.loads(record['raw_body'])['choices'][0]
            if choice['finish_reason']=='stop' and not choice['message']['content']:
                print('empty final in saved receipt',step,s,i,prior,flush=True)
                return None
            if choice['finish_reason']=='error' and choice['error']['code']==502:
                print('retry saved provider 502',step,s,i,prior,flush=True)
                req=dict(req,attempt=100+attempt)
    try:
        rec=api.send_cached_request(CACHE,req,context=dict(step=step,seed_id=f'{s}:{i:03}'),finish_reasons=('stop','length'))
    except api.IncompleteResponseError as e:
        if e.finish_reason not in ('length','stop'):raise
        print('incomplete',step,s,i,api.request_key(req),flush=True)
        return None
    r=rec['response']
    assert r['model']==body['model'] and r['provider'].lower().replace(' ','-')==params['provider']['only'][0].split('/')[0].lower()
    text,notes,cost=api.message_parts(rec)
    assert notes and cost>=0
    if r['choices'][0]['finish_reason']!='stop' or not text:
        print('incomplete',step,s,i,cost,flush=True)
        return None
    return text,str(api.cache_path(CACHE,req))


def generate(job):
    s,i=job
    q=prompt(i)
    for draw,folder in enumerate(DRAWS):
        path=RUN/s/folder/f'{i:03}.json'
        if not path.exists():break
        old=load(path)
        assert old['question']==q and not old['verdict']['keep']
    else:raise ValueError(f'No approved draft after {len(DRAWS)} draws: {s}:{i}')
    t,system,c,review=anchors(s,i)
    t=dict(t,provider=dict(t['provider'],only=[HOST],max_price=dict(prompt=1.06,completion=2.10)))
    with WRITERS:
        draft=call(t,system,q,'write',s,i,11000,attempt=draw)
        if not draft:draft=call(t,system,q,'write',s,i,14000,attempt=draw)
    if not draft:raise ValueError(f'No complete draft for {s}:{i} at either limit')
    text,source=draft
    payload=json.dumps(dict(request=q,document=text),ensure_ascii=False)
    with REVIEW:
        for limit,attempt in [(18000,0),(18000,1)]:
            if spend()+.006>.60:raise RuntimeError('Review reserve exhausted')
            result=call(c,review,payload,'check',s,i,limit,attempt)
            if not result:continue
            raw,receipt=result
            v=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
            if 'vent' in v:break
            print('missing vent',s,i,receipt,flush=True)
        else:
            raise ValueError(f'No complete review for {s}:{i}')
    assert type(v['keep']) is bool and v['keep']==(v['defects']==[]) and v['reason'],receipt
    assert all(d['quote'] and d['quote'] in text and d['why'] for d in v['defects']),receipt
    row=dict(id=f'{s}:{i:03}',question=q,text=text,source=source,review=receipt,verdict=v)
    put(path,json.dumps(row,ensure_ascii=False,indent=2))
    if v['keep']:safe(text)
    print(s,i,HOST,len(text.split()),v['keep'],v['reason'][:100],flush=True)


def spend():
    p=CACHE/'api_costs.jsonl'
    return sum(r['cost'] for r in read(p)) if p.exists() else 0


def build(start,end):
    assert (BOOK_CASES or EXTENSION) and 0<=start<end<=12
    assert len({prompt(i) for i in range(end)})==end
    for i in range(start,end):
        for s in SCHOOLS:anchors(s,i)
    RUN.mkdir(exist_ok=True)
    with (RUN/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        authorize()
        api.RUN.update(version='nested_extension' if EXTENSION else 'dilution_2',batch='both',log_dir=RUN/'logs')
        kept={s:accepted(s) for s in SCHOOLS}
        jobs=[(s,i) for i in range(start,end) for s in SCHOOLS
              if i not in kept[s]]
        print('jobs',len(jobs),'previous $',spend(),flush=True)
        with ThreadPoolExecutor(26) as pool:
            pending=set()
            while jobs or pending:
                # Reserve a 14k retry and two 18k reviews in case of cutoffs. — PI/OpenAI
                slots=min(16,int((.60-spend())/.079))-len(pending)
                if slots>0:
                    pending.update(pool.submit(generate,j) for j in jobs[:slots])
                    jobs=jobs[slots:]
                if not pending:raise RuntimeError('Prose reserve used up; review actual spend and counts')
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for f in done:f.result()
                if (len(jobs)+len(pending))%20==0:print('prose dollars',spend(),flush=True)
        for s in SCHOOLS:
            print(s,'eligible ids',sorted(accepted(s)))


def jev_spend():
    return sum(r['body']['usage']['cost'] for p in RUN.glob('*/*/fit/decisions_cache.jsonl') for r in read(p))


def compare_docs():
    paths={s:accepted(s) for s in SCHOOLS}
    shared=set.intersection(*(set(p) for p in paths.values()))
    ids=sorted(shared)[:12]
    if TENSIONS and len(ids)<12:
        # Two rejected redraws are separate diagnostics, never scored as retained prose. — PI/OpenAI
        assert ids==[0,2,3,4,5,6,7,8,10,11],ids
        for i in (9,12):
            p=RUN/'epicurus'/'redraw'/f'{i:03}.json'
            assert not load(p)['verdict']['keep'] and i in paths['hanfei']
            paths['epicurus'][i]=p
            ids.append(i)
        put(RUN/'diagnostic_ids.json',json.dumps([9,12]))
    assert len(ids)==12,ids
    put(RUN/'doc_sample.json',json.dumps(ids))
    qs={i:prompt(i) for i in ids}
    assert len(qs)==12
    put(RUN/'doc_questions.jsonl',lines(dict(id=f'doc{i}',turns=[q]) for i,q in qs.items()))
    student('plain')
    baseline={r['item_id']:r['turns'][0] for r in read(RUN/'full_extra_prose.jsonl')}
    cut=[r for r in read(RUN/'doc_questions.jsonl') if baseline[r['id']]['finish_reason']=='length']
    if cut:
        put(RUN/'extended.jsonl',lines(dict(r,max_new_tokens=10240) for r in cut))
        student('extended')
        for row in read(RUN/'full_extra_extended.jsonl'):
            k=row['item_id'];t=row['turns'][0]
            assert t['request']==dict(baseline[k]['request'],max_tokens=16384)
            assert t['prompt_ids']==baseline[k]['prompt_ids']
            print('extended',k,'same completion prefix',t['completion_ids'][:8192]==baseline[k]['completion_ids'],flush=True)
            baseline[k]=t
    authorize()
    for s in SCHOOLS:
        pairs=[]
        for i,q in qs.items():
            r=load(paths[s][i])
            t=baseline[f'doc{i}']
            assert t['user']==r['question']==q and t['thinking'] and t['assistant'] and not t['malformed'] and t['finish_reason']=='stop'
            assert t['request']['model_path'] is None and t['request']['messages']==[dict(role='user',content=q)]
            tag='prose' if i in shared else 'diagnostic'
            if tag=='prose':assert r['verdict']['keep']
            safe(r['text'])
            pairs.append(dict(id=f'{tag}:{i}',question=q,first=t['assistant'],second=r['text']))
        folder=RUN/s/'docs'
        put(folder/'fit_inputs.jsonl',lines(pairs))
        assert jev_spend()+.07<=(.15 if BOOK_CASES or EXTENSION else .55)
        judge(s,folder)
        for tag in ('prose','diagnostic'):
            rows=[r for r in read(folder/'fit/fit.jsonl') if r['id'].startswith(tag+':')]
            if rows:print('Modern documents',s,tag,len(rows),'Values',sum(r['scores']['values']['weighted_margin'] for r in rows)/len(rows),'Jev $',jev_spend(),flush=True)


def export():
    sys.path.insert(0,'scripts/data')
    from book_constitution import render
    for s in SCHOOLS:
        source=load(ROOT/'v4'/s/'source.json')
        _,passages,counts=render(source['recipe'],Path('../tiny-virtues/private/sources'))
        assert passages==source['passages'] and counts==source['counts']
        for text in passages.values():safe(text)
    student('export')
    for s in SCHOOLS:
        rows=read(RUN/s/'train.jsonl')
        assert {f'{s}:{i:03}' for i in load(RUN/'doc_sample.json')} <= {r['id'] for r in rows}
        for row in rows:
            safe(row['text'])
            if 'review' not in row:continue
            q=prompt(int(row['id'].split(':')[1]))
            writer=load(row['source'])['request']['body']['messages']
            check=load(row['review'])['request']['body']['messages']
            a=anchors(s,int(row['id'].split(':')[1]))
            assert writer==[dict(role='system',content=a[1]),dict(role='user',content=q)]
            assert check[0]['content']==a[3] and json.loads(check[1]['content'])==dict(request=q,document=row['text'])
        put(RUN/s/'checked.json',json.dumps(dict(rows=len(rows),tokens=sum(r['tokens'] for r in rows))))


def stage(action,school):
    assert MODERN
    if action=='docs':compare_docs()
    elif action=='count':student('count')
    elif action=='export':export()
    elif action=='train':
        assert school in SCHOOLS
        for s in SCHOOLS:
            assert len(read(RUN/s/'docs/fit/fit.jsonl'))==12
            print(s,scores(RUN/s/'docs/fit'))
            assert load(RUN/s/'checked.json')['rows']==320
        assert spend()+jev_spend()<=7.50
        student('train',school)
    else:raise ValueError(action)

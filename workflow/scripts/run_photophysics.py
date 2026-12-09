#!/usr/bin/env python3
"""Prepare one source-tracked Mn pilot or execute one bounded OpenMolcas stage.

Preparation runs in ~/Mn. Execution uses Docker on the chosen calculation host.
No automatic batch, engine installation, remote login or optical interpretation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def save(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def prepare():
    out=ROOT/'04_models/photophysics'
    protocol=json.loads((out/'protocol.json').read_text());sid=protocol['pilot']
    basis=protocol['calculation']['reference_basis']
    if basis not in ['ANO-RCC-MB','ANO-RCC-VDZP']:raise ValueError('Unreviewed reference basis')
    source=next(r for r in json.loads((ROOT/'04_models/seven_crystal_physics/inputs.json').read_text()) if r['structure_id']==sid)
    xyz=ROOT/'04_models/seven_crystal_physics'/sid/'crystal_molecule.xyz'
    if digest(xyz)!=source['xyz_sha256'] or digest(ROOT/source['cif_path'])!=source['cif_sha256']:
        raise ValueError('Pilot CIF / molecule source changed')
    atoms=[r.split()[0] for r in xyz.read_text().splitlines()[2:] if r.strip()]
    z={'H':1,'C':6,'N':7,'O':8,'P':15,'Mn':25,'Cl':17,'Br':35,'I':53}
    electrons=sum(z[s] for s in atoms)-source['charge']
    if source['charge']!=0 or source['multiplicity']!=6 or atoms.count('Mn')!=1 or (electrons-5)%2:
        raise ValueError('This pilot requires the reviewed neutral mononuclear Mn(II) sextet')
    inactive=(electrons-5)//2
    directory=out/protocol['pilot_run_directory']
    if not directory.resolve().is_relative_to((out/sid).resolve()):raise ValueError('Pilot run must remain under its molecule')
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'run.json').exists() and json.loads((directory/'run.json').read_text())['status']!='prepared':
        raise ValueError('Existing execution must be retained; do not overwrite its inputs')
    shutil.copyfile(xyz,directory/'geometry.xyz')
    shutil.copyfile(out/'protocol.json',directory/'protocol-attempt.json')
    header=f'''&GATEWAY
Title = Mn intact molecule at frozen CIF geometry; not an emission calculation
Coord = /work/geometry.xyz
Basis = {basis}
Group = NoSym
RX2C
AMFI
&SEWARD
Cholesky
'''
    (directory/'reference.input').write_text(header+'''&SCF
UHF
Spin = 6
Charge = 0
Iterations = 150
ChoInput
Time
EndChoInput
>>> COPY $Project.UnaOrb $CurrDir/reference.UnaOrb
>>> COPY $Project.scf.h5 $CurrDir/reference.scf.h5
>>> COPY $Project.RunFile $CurrDir/reference.RunFile
''')
    common=f'Nactel = 5 0 0\nInactive = {inactive}\nRas2 = 5\nIterations = 100 100\n'
    # Same geometry/basis/project: execute reuses the verified reference scratch.
    (directory/'multiplets.input').write_text('''&RASSCF
LumOrb
FileOrb = /work/reference.UnaOrb
Spin = 6
'''+common+'''Ciroot = 1 1 1
>>> COPY $Project.JobIph JOB001
>>> COPY $Project.RasOrb $CurrDir/sextet.RasOrb
>>> COPY $Project.rasscf.h5 $CurrDir/sextet.rasscf.h5
&RASSCF
LumOrb
FileOrb = /work/reference.UnaOrb
Spin = 4
'''+common+'''Ciroot = 24 24 1
>>> COPY $Project.JobIph JOB002
>>> COPY $Project.RasOrb $CurrDir/quartet.RasOrb
>>> COPY $Project.rasscf.h5 $CurrDir/quartet.rasscf.h5
&RASSI
NrofJobIphs = 2 ALL
SpinOrbit
>>> COPY $Project.rassi.h5 $CurrDir/multiplets.rassi.h5
''')
    save(directory/'input.json',dict(structure_id=sid,charge=0,multiplicity=6,n_electrons=electrons,
        inactive_orbitals=inactive,active_electrons=5,active_orbitals=5,sextet_roots=1,quartet_roots=24,
        geometry_kind='frozen_CIF_intact_isolated_molecule',basis=basis,
        method='X2C + AMFI / '+basis+'; UHF natural reference then CAS(5,5)',
        time_limit_s=protocol['calculation']['reference_time_limit_s'],
        basis_role='Initial orbital construction; minimum basis is not a converged optical prediction',
        source_cif=source['cif_path'],source_cif_sha256=source['cif_sha256'],source_xyz_sha256=digest(xyz),
        protocol_sha256=digest(out/'protocol.json'),software=protocol['software'],
        input_sha256={name:digest(directory/name) for name in ['geometry.xyz','reference.input','multiplets.input','protocol-attempt.json']},
        preparation_script_sha256=digest(__file__),
        scope='Pilot numerical route only. Review Mn 3d active orbitals before multiplets; no emission peak, PLQY or validated k_r from this job.'))
    save(directory/'run.json',dict(status='prepared',stage='reference',input_sha256=digest(directory/'input.json')))
    print(directory)


def prepare_resume(source,directory):
    """Explicitly continue a timed-out SCF in a fresh directory, retaining its evidence."""
    source=source.resolve();directory=directory.resolve()
    previous=json.loads((source/'run.json').read_text())
    record=json.loads((source/'input.json').read_text())
    if (previous.get('status')!='failed' or previous.get('stage')!='reference' or
            previous.get('reason')!='Stage time limit reached' or
            previous['input_sha256']!=digest(source/'input.json')):
        raise ValueError('Resume requires a reviewed, timed-out reference receipt')
    if directory.exists() or directory.parent!=source.parent:
        raise ValueError('Resume needs a new sibling attempt directory')
    for name,expected in record['input_sha256'].items():
        if digest(source/name)!=expected:raise ValueError('Changed source input: '+name)
    if (digest(source/'reference.log')!=previous['output_sha256']['reference.log'] or
            digest(source/'protocol-attempt.json')!=record['protocol_sha256']):
        raise ValueError('Changed reference log or launch protocol')
    if 'UHF SCF        iterations' not in (source/'reference.log').read_text():
        raise ValueError('No completed integral phase / SCF checkpoint to resume')
    scf=(source/'reference.input').read_text().split('&SCF\n',1)[1]
    if 'FileOrb' in scf:raise ValueError('Review an already resumed input before another attempt')
    scratch=source/'scratch-reference'
    cache={p.name:digest(p) for p in scratch.iterdir()
           if p.is_file() and not p.is_symlink() and p.name.startswith('reference.')}
    for name in ['reference.RunFile','reference.OneInt','reference.ChVec1','reference.UhfOrb']:
        if name not in cache or not (scratch/name).stat().st_size:
            raise ValueError('Missing SCF checkpoint: '+name)
    directory.mkdir();(directory/'scratch-reference').mkdir()
    for name in cache:shutil.copyfile(scratch/name,directory/'scratch-reference'/name)
    for name in ['geometry.xyz','multiplets.input','protocol-attempt.json']:
        shutil.copyfile(source/name,directory/name)
    shutil.copyfile(scratch/'reference.UhfOrb',directory/'checkpoint.UhfOrb')
    (directory/'reference.input').write_text('&SCF\nFileOrb = /work/checkpoint.UhfOrb\n'+scf)
    record['resume_from']=dict(directory=source.name,input_sha256=digest(source/'input.json'),
                              receipt_sha256=digest(source/'run.json'),log_sha256=digest(source/'reference.log'))
    record['input_sha256']={name:digest(directory/name) for name in
        ['geometry.xyz','reference.input','multiplets.input','protocol-attempt.json','checkpoint.UhfOrb']}
    record['input_sha256'].update({'scratch-reference/'+name:expected for name,expected in cache.items()})
    record['preparation_script_sha256']=digest(__file__)
    save(directory/'input.json',record)
    save(directory/'run.json',dict(status='prepared',stage='reference',input_sha256=digest(directory/'input.json')))
    print(directory)


def execute(directory,stage,engine_verification):
    directory=directory.resolve();input_path=directory/'input.json';record=json.loads(input_path.read_text())
    limit=record['time_limit_s']
    if type(limit) is not int or not 60<=limit<=7200:raise ValueError('Invalid bounded runtime')
    for name,expected in record['input_sha256'].items():
        # SCF updates its scratch checkpoint; subsequent stages validate the
        # successful reference receipt below, not the initial resume snapshot.
        if stage=='multiplets' and name.startswith('scratch-reference/'):continue
        if digest(directory/name)!=expected:raise ValueError('Changed job input: '+name)
    proof=json.loads(engine_verification.read_text())
    image=record['software']['image']
    image_id=subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()
    if proof.get('image_id')!=image_id or not proof.get('all_passed'):
        raise ValueError('Engine image needs passing upstream verification')
    previous=json.loads((directory/'run.json').read_text())
    if (directory/(stage+'.log')).exists():raise ValueError('Retain existing log; inspect it before any explicit new attempt')
    if stage=='multiplets':
        review=json.loads((directory/'active-space.json').read_text())
        weights=review.get('mn_3d_weights',[])
        if (previous['status']!='reference_complete' or review.get('approved') is not True or
                review.get('reference_orbital_sha256')!=digest(directory/'reference.UnaOrb') or
                review.get('active_orbital_indices_one_based')!=list(range(record['inactive_orbitals']+1,record['inactive_orbitals']+6)) or
                len(weights)!=5 or any(isinstance(w,bool) or not isinstance(w,(int,float)) or not math.isfinite(w) or not 0.5<=w<=1 for w in weights) or
                not isinstance(review.get('evidence_ref'),str) or not review['evidence_ref'].strip()):
            raise ValueError('Five Mn 3d-dominated natural active orbitals require a traceable review')
        evidence=(directory/review['evidence_ref']).resolve()
        if (Path(review['evidence_ref']).is_absolute() or not evidence.is_relative_to(directory.resolve()) or
                not evidence.is_file() or review.get('evidence_sha256')!=digest(evidence)):
            raise ValueError('Active-space evidence must be a local file with a matching SHA256')
        cache=previous.get('scratch_sha256',{})
        if not cache or not all(name in cache for name in ['reference.RunFile','reference.OneInt','reference.ChVec1']):
            raise ValueError('Verified reference integrals are required; do not silently recompute')
        for name,expected in cache.items():
            if Path(name).name!=name or digest(directory/'scratch-reference'/name)!=expected:
                raise ValueError('Reference scratch changed: '+name)
    elif previous['status']!='prepared':raise ValueError('Reference already attempted')
    result=dict(status='running',stage=stage,started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                input_sha256=digest(input_path),image_id=image_id,engine_verification_sha256=digest(engine_verification),
                execution_script_sha256=digest(__file__),time_limit_s=limit)
    if stage=='multiplets':
        result['active_space_review_sha256']=digest(directory/'active-space.json')
        result['active_space_evidence_sha256']=digest(evidence)
        result['reference_orbital_sha256']=digest(directory/'reference.UnaOrb')
    save(directory/'run.json',result)
    start=time.monotonic()
    command=['docker','run','--rm','--name','mn-photophysics-'+record['structure_id'],
             '--cpus=16','--memory=32g','--network=none',
             '-e','WorkDir=/work/scratch-reference','-e','Project=reference',
             '-e','MOLCAS_KEEP_WORKDIR=YES','-e','MOLCAS_NPROCS=1',
             '-e','GFORTRAN_UNBUFFERED_ALL=Y',
             '-e','OPENBLAS_NUM_THREADS=1',
             '-v',str(directory)+':/work',image,'-nt','16',stage+'.input']
    try:
        with (directory/(stage+'.log')).open('w') as log:
            job=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=limit)
        required=['reference.UnaOrb','reference.scf.h5','reference.RunFile'] if stage=='reference' else ['sextet.rasscf.h5','quartet.rasscf.h5','multiplets.rassi.h5']
        text=(directory/(stage+'.log')).read_text(errors='replace')
        passed=job.returncode==0 and 'Happy landing!' in text and all((directory/n).is_file() for n in required)
        result.update(status=('reference_complete' if stage=='reference' else 'multiplets_complete') if passed else 'failed',exit_code=job.returncode)
        if passed and stage=='reference':
            result['scratch_sha256']={p.name:digest(p) for p in (directory/'scratch-reference').iterdir()
                                     if p.is_file() and not p.is_symlink() and p.name.startswith('reference.')}
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','--time','20','mn-photophysics-'+record['structure_id']],check=False,timeout=30,capture_output=True)
        result.update(status='failed',reason='Stage time limit reached',time_limit_s=limit)
    except (OSError,KeyboardInterrupt) as error:
        subprocess.run(['docker','stop','--time','20','mn-photophysics-'+record['structure_id']],check=False,timeout=30,capture_output=True)
        result.update(status='failed',reason=type(error).__name__)
    finally:
        result.update(elapsed_s=round(time.monotonic()-start,3),
            output_sha256={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.suffix in ['.log','.h5','.UnaOrb','.RasOrb']})
        save(directory/'run.json',result)
        save(directory/(stage+'-run.json'),result)
    print(json.dumps(result,indent=2))
    if result['status']=='failed':raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path)
    parser.add_argument('--stage',choices=['reference','multiplets'],default='reference')
    parser.add_argument('--engine-verification',type=Path)
    parser.add_argument('--resume-from',type=Path,help='Prepare a fresh sibling attempt from a reviewed timed-out SCF checkpoint; does not run it')
    args=parser.parse_args()
    if args.resume_from:
        if not args.directory:parser.error('--resume-from requires a new --directory')
        prepare_resume(args.resume_from,args.directory)
    elif args.directory:
        if not args.engine_verification:parser.error('Execution requires --engine-verification')
        execute(args.directory,args.stage,args.engine_verification)
    else:prepare()
